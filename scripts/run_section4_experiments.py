import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.utils import class_weight
from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.combine import SMOTETomek, SMOTEENN

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------------------------------------------------
# 1. Load Sanitized Dataset (3,588 unique rows)
# ---------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "cic_iov_2024_sanitized.csv")

df = pd.read_csv(DATA_PATH)
drop_cols = [c for c in ["ID", "category", "specific_class"] if c in df.columns]
df = df.drop(columns=drop_cols)

X_all = df.drop(columns=["label"])
y_raw = df["label"].astype(str)

# Encode: Attack = 0, Benign = 1 (matches original notebook LabelEncoder order)
label_encoder = LabelEncoder()
y_all = label_encoder.fit_transform(y_raw)
ATTACK_IDX = list(label_encoder.classes_).index("Attack")

# ---------------------------------------------------------------------
# 2. Leakage-Free Pipeline (Algorithm 2):
#    Stratified Split -> Train-only MI Feature Selection -> Scaling
# ---------------------------------------------------------------------
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=SEED, stratify=y_all
)

k_best = 5
selector = SelectKBest(mutual_info_classif, k=k_best)
X_train_sel = selector.fit_transform(X_train_raw, y_train)
X_test_sel = selector.transform(X_test_raw)
selected_features = list(X_train_raw.columns[selector.get_support()])
print(f"Train-only selected features (k={k_best}): {selected_features}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_sel)
X_test_scaled = scaler.transform(X_test_sel)

# ---------------------------------------------------------------------
# 3. Phase 1: Train Unsupervised VAE on Benign Training Data Only
# ---------------------------------------------------------------------
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def build_vae(original_dim=5, latent_dim=2):
    encoder_inputs = layers.Input(shape=(original_dim,))
    x = layers.Dense(16, activation="relu")(encoder_inputs)
    x = layers.Dense(8, activation="relu")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])
    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

    latent_inputs = layers.Input(shape=(latent_dim,))
    x = layers.Dense(8, activation="relu")(latent_inputs)
    x = layers.Dense(16, activation="relu")(x)
    decoder_outputs = layers.Dense(original_dim)(x)
    decoder = Model(latent_inputs, decoder_outputs, name="decoder")

    class VAE(Model):
        def __init__(self, enc, dec, **kwargs):
            super().__init__(**kwargs)
            self.encoder = enc
            self.decoder = dec
            self.mse = tf.keras.losses.MeanSquaredError()

        def train_step(self, data):
            with tf.GradientTape() as tape:
                zm, zlv, z_sample = self.encoder(data)
                recon = self.decoder(z_sample)
                recon_loss = self.mse(data, recon)
                kl_loss = -0.5 * tf.reduce_mean(
                    tf.reduce_sum(1 + zlv - tf.square(zm) - tf.exp(zlv), axis=1)
                )
                total_loss = recon_loss + kl_loss
            grads = tape.gradient(total_loss, self.trainable_weights)
            self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
            return {"loss": total_loss}

    vae = VAE(encoder, decoder)
    vae.compile(optimizer=tf.keras.optimizers.Adam())
    return vae, encoder, decoder


BENIGN_IDX = 1 - ATTACK_IDX
X_train_benign = X_train_scaled[y_train == BENIGN_IDX]
vae, encoder, decoder = build_vae(original_dim=k_best, latent_dim=2)
vae.fit(X_train_benign, epochs=20, batch_size=32, verbose=0)

# Freeze VAE and generate enriched features [x_can, z_mean, recon_error]
def enrich_features(X_data):
    z_mean, _, _ = encoder.predict(X_data, verbose=0)
    recon = decoder.predict(z_mean, verbose=0)
    recon_err = np.mean(np.square(X_data - recon), axis=1).reshape(-1, 1)
    return np.concatenate([X_data, z_mean, recon_err], axis=1)


X_train_hybrid = enrich_features(X_train_scaled)
X_test_hybrid = enrich_features(X_test_scaled)

# ---------------------------------------------------------------------
# 4. Model Builders (A-TVAE / Standalone Transformer / MLP)
# ---------------------------------------------------------------------
def transformer_encoder(inputs, head_size=128, num_heads=4, ff_dim=4, dropout=0.0):
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + inputs)
    ffn = tf.keras.Sequential([layers.Dense(ff_dim, activation="relu"), layers.Dense(inputs.shape[-1])])
    x = ffn(x)
    x = layers.Dropout(dropout)(x)
    return layers.LayerNormalization(epsilon=1e-6)(x)


def build_transformer_classifier(input_dim):
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Reshape((input_dim, 1))(inputs)
    x = layers.Dense(32, activation="relu")(x)
    x = transformer_encoder(x, head_size=128, num_heads=4, ff_dim=4, dropout=0.0)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mlp_baseline(input_dim):
    model = tf.keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def evaluate_attack_metrics(y_true, y_pred):
    return {
        "Precision": precision_score(y_true, y_pred, pos_label=ATTACK_IDX, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=ATTACK_IDX, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, pos_label=ATTACK_IDX, zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
    }


def measure_keras_latency_ms(model, X_sample):
    _ = model.predict(X_sample[:10], verbose=0)  # warm-up
    t0 = time.perf_counter()
    _ = model.predict(X_sample, verbose=0)
    return ((time.perf_counter() - t0) / len(X_sample)) * 1000.0


# ---------------------------------------------------------------------
# 5. Run Section IV: A-TVAE Across All 7 Resampling Techniques
# ---------------------------------------------------------------------
resamplers = {
    "A-TVAE-RandomOverSampler": RandomOverSampler(random_state=SEED),
    "A-TVAE-SMOTE-ENN": SMOTEENN(random_state=SEED),
    "A-TVAE-Borderline-SMOTE": BorderlineSMOTE(random_state=SEED),
    "A-TVAE-SMOTE": SMOTE(random_state=SEED),
    "A-TVAE-SMOTE-Tomek": SMOTETomek(random_state=SEED),
    "A-TVAE-ENN (Undersampling)": EditedNearestNeighbours(),
    "A-TVAE-ADASYN": ADASYN(random_state=SEED),
}

results_table = []
atvae_params, atvae_latency = None, None

for name, sampler in resamplers.items():
    X_res, y_res = sampler.fit_resample(X_train_hybrid, y_train)
    model = build_transformer_classifier(X_train_hybrid.shape[1])
    model.fit(X_res, y_res, epochs=20, batch_size=32, verbose=0)
    y_pred = (model.predict(X_test_hybrid, verbose=0) > 0.5).astype(int).flatten()
    metrics = evaluate_attack_metrics(y_test, y_pred)
    results_table.append({"Model": name, **metrics})
    if name == "A-TVAE-RandomOverSampler":
        atvae_params = model.count_params()
        atvae_latency = measure_keras_latency_ms(model, X_test_hybrid)

# ---------------------------------------------------------------------
# 6. Run Section IV Baselines (Complexity & Protocol Matched)
# ---------------------------------------------------------------------
# 6a. Standalone Transformer (RandomOverSampler, no VAE enrichment)
ro_raw = RandomOverSampler(random_state=SEED)
X_tr_ro, y_tr_ro = ro_raw.fit_resample(X_train_scaled, y_train)
standalone_tf = build_transformer_classifier(X_train_scaled.shape[1])
standalone_tf.fit(X_tr_ro, y_tr_ro, epochs=20, batch_size=32, verbose=0)
y_pred_tf = (standalone_tf.predict(X_test_scaled, verbose=0) > 0.5).astype(int).flatten()
results_table.append({"Model": "Standalone Transformer", **evaluate_attack_metrics(y_test, y_pred_tf)})
tf_params = standalone_tf.count_params()
tf_latency = measure_keras_latency_ms(standalone_tf, X_test_scaled)

# 6b. Decision Tree Baseline (RandomOverSampler)
dt = DecisionTreeClassifier(random_state=SEED)
dt.fit(X_tr_ro, y_tr_ro)
t0 = time.perf_counter()
y_pred_dt = dt.predict(X_test_scaled)
dt_latency = ((time.perf_counter() - t0) / len(X_test_scaled)) * 1000.0
results_table.append({"Model": "Decision Tree (Baseline)", **evaluate_attack_metrics(y_test, y_pred_dt)})

# 6c. Baseline MLP with Inverse Class Weights (No Resampling)
weights = class_weight.compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
cw_dict = {i: weights[i] for i in range(len(weights))}
mlp = build_mlp_baseline(X_train_scaled.shape[1])
mlp.fit(X_train_scaled, y_train, epochs=10, batch_size=32, class_weight=cw_dict, verbose=0)
y_pred_mlp = (mlp.predict(X_test_scaled, verbose=0) > 0.5).astype(int).flatten()
results_table.append({"Model": "Baseline (MLP / Weights)", **evaluate_attack_metrics(y_test, y_pred_mlp)})
mlp_params = mlp.count_params()
mlp_latency = measure_keras_latency_ms(mlp, X_test_scaled)

# ---------------------------------------------------------------------
# 7. Print Summary Tables (Table V & Table VI)
# ---------------------------------------------------------------------
print("\n=== TABLE V: Attack Class Performance Comparison ===")
print(pd.DataFrame(results_table).to_string(index=False, float_format="%.4f"))

print("\n=== TABLE VI: Computational Complexity & Inference Time ===")
complexity_df = pd.DataFrame([
    {"Model": "Decision Tree (Baseline)", "Trainable Parameters": "Non-parametric", "Inference Time (ms/sample)": f"{dt_latency:.2f} ms"},
    {"Model": "Baseline (MLP)", "Trainable Parameters": mlp_params, "Inference Time (ms/sample)": f"{mlp_latency:.2f} ms"},
    {"Model": "Standalone Transformer", "Trainable Parameters": tf_params, "Inference Time (ms/sample)": f"{tf_latency:.2f} ms"},
    {"Model": "A-TVAE (Proposed)", "Trainable Parameters": atvae_params, "Inference Time (ms/sample)": f"{atvae_latency:.2f} ms"},
])
print(complexity_df.to_string(index=False))