#-----------Coding of Deep learning Models-----------------------------

import os, re, gc, random
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, \
                            precision_score, recall_score, f1_score, accuracy_score

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Embedding, Input, LSTM, Bidirectional, Dropout, Dense, Layer, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

SEED        = 42
DATA_PATH   = "unique_tweets1.xlsx"
TEXT_COL    = "text"
LABEL_COL   = "label"

NUM_WORDS   = 40000
OOV_TOKEN   = "<OOV>"
MAXLEN      = 80
EMBED_DIM   = 300
BATCH_SIZE  = 48
EPOCHS      = 15
VAL_SIZE    = 0.15
TEST_SIZE   = 0.15

EMB_PATH        = "cc.ne.300.vec"
FREEZE_EPOCHS   = 3
L2_STRENGTH     = 1e-4

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

def save_fig(path: str):
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()

df = pd.read_excel(DATA_PATH)

def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=[LABEL_COL, TEXT_COL]).copy()
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df = df.dropna(subset=[LABEL_COL]).copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    df = df[~df[LABEL_COL].isin([3, 11])].copy()
    df = df.drop_duplicates(subset=[TEXT_COL])

    nepali_stopwords = set([
        "मा","को","ले","लाई","भएको","र","छ","छन्","हो","था","गरेको","एक","थियो","भए","गर्छ","गरे","तर","भनी","गरेका","कि",
        "अक्सर","अगािड","अझै","अनुसार","अन्तगर्त","अन्य","अन्यत्र","अन्यथा","अब","अरू","अरूलाई","अकार्े","अथार्त","अलग",
        "आए","आजको","आठ","आत्म","आिद","आफू","आफूलाई","आफैलाई","आफ्नै","आफ्नो","आयो","उदाहरण","उन","उनको","उनले","उप",
        "उहाँलाई","एउटै","एक","एकदम","आैं","कतै","कम से कम","कसरी","कसै","कसैले","कहाँबाट","किहलेकाहीं","किहल्यै","कहीं",
        "का","कि","किन","किनभने","कुनै","कुरा","कृपया","के","केिह","केही","को","कोही","क्रमश","गए","गिर","गरी","गरेका",
        "गरेको","गरेर","गराैं","गछर्","गछुर्","गदर्ै","गनर्","गनर्ु","गनर्ुपछर्","गनर्े","गयार्ैं","गैर","चाँडै","चार","चाले",
        "चाहनुहुन्छ","चाहन्छु","चािहए","छ","छन्","छु","छैन","छाैँ","छाैं","जताततै","जब","जबिक","जसको","जसबाट","जसमा","जसलाई",
        "जसले","जस्तै","जस्तो","जस्तोसुकै","जहाँ","जान","जािहर","जुन","जे","जो","ठीक","त","तत्काल","तथा","तदनुसार","तपाइँको",
        "तपाइर्ं","तर","तल","तापिन","तिनी","तिनीहरू","तिनीहरूको","तिनीहरूलाई","तिनीहरूले","तिमी","तिर","ती","तीन","तुरुन्तै",
        "तेस्रो","त्यसकारण","त्यसपिछ","त्यसमा","त्यसैले","त्यहाँ","त्यो","थिए","थिएन","थिएनन्","थियो","दिए","दिनुभयो","दिनुहुन्छ",
        "दुई","देख","देिख","देिखन्छ","देिखयो","देखे","देखेको","देखेर","देख्न","दोश्रो","दोस्रो","धेरै","न","निजकै","नत्र","नयाँ",
        "निम्त","निम्न","निम्नानुसार","निर्दिष्ट","नै","नौ","पक्का","पक्कै","पिछ","पिछल्लो","पटक","पिन","पछर्","पथ्यार्े","पयार्प्त",
        "पिहले","पिहलो","पिहल्यै","पाँच","पाँचाैं","पूवर्","प्रित","प्रत्येक","प्लस","फेिर","बने","बन्द","बन्न","बरु","बाटो","बारे",
        "बािहर","बाहेक","बीच","बीचमा","भए","भएको","भन","भने","भने्","भन्छन्","भन्छु","भन्दा","भन्नुभयो","भन्ने","भर","भित्र","भित्रि",
        "म","मलाई","मा","मात्र","माथि","मुख्य","मेरो","यति","यथोचित","यदि","यद्यपि","यस","यसको","यसपिछ","यसबाहेक","यसरी","यसो",
        "यस्तो","यहाँ","यहाँसम्म","या","यी","यो","र","रही","रहेका","रहेको","राखे","राख्छ","राम्रो","रूप","लगभग","लाई","लागि","ले",
        "विरपिर","वास्तवमा","वाहेक","विरुद्ध","विशेष","शायद","सँग","सँगै","सक्छ","सट्टा","सधैं","सबै","सबैलाई","समय","सम्भव","सम्म",
        "सही","साँच्चै","सात","साथ","साथै","सायद","सारा","सो","सोध्न","सोही","स्पष्ट","हरे","हरेक","हामी","हामीलाई","हाम्रो","हुँ",
        "हुन","हुने","हुनेछ","हुन्","हुन्छ","हो","होइन","होइनन्","होला","होस्"
    ])

    url_pat   = re.compile(r"http\S+"); user_pat = re.compile(r"@\w+")
    hash_pat  = re.compile(r"#\w+")
    emoji_pat = re.compile("[" "\U0001F600-\U0001F64F"
                           "\U0001F300-\U0001F5FF"
                           "\U0001F680-\U0001F6FF"
                           "\U0001F1E0-\U0001F1FF" "]+", flags=re.UNICODE)

    def clean_text(t: str) -> str:
        t = str(t)
        t = url_pat.sub(" ", t)
        t = user_pat.sub(" ", t)
        t = hash_pat.sub(" ", t)
        t = emoji_pat.sub(" ", t)
        t = re.sub(r"[^\w\s]", " ", t)
        t = re.sub(r"\d+", " ", t)
        t = re.sub(r"\s+", " ", t).strip().lower()
        toks = [w for w in t.split() if w not in nepali_stopwords]
        return " ".join(toks)

    df["clean_text"] = df[TEXT_COL].map(clean_text)
    return df[df["clean_text"].str.strip() != ""].copy()

df = preprocess_dataset(df)

unique_labels = sorted(df[LABEL_COL].unique().tolist())
label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
id2label = {i: lbl for lbl, i in label2id.items()}
df["label_id"] = df[LABEL_COL].map(label2id).astype(int)
num_classes = len(unique_labels)

X_all = df["clean_text"].tolist()
y_all = df["label_id"].values

X_tmp, X_test_texts, y_tmp, y_test_ids = train_test_split(
    X_all, y_all, test_size=TEST_SIZE, random_state=SEED, stratify=y_all
)
val_ratio = VAL_SIZE / (1.0 - TEST_SIZE)
X_train_texts, X_val_texts, y_train_ids, y_val_ids = train_test_split(
    X_tmp, y_tmp, test_size=val_ratio, random_state=SEED, stratify=y_tmp
)

tokenizer = Tokenizer(num_words=NUM_WORDS, oov_token=OOV_TOKEN)
tokenizer.fit_on_texts(X_train_texts)

def to_pad(xs):
    return pad_sequences(tokenizer.texts_to_sequences(xs), maxlen=MAXLEN, padding="post", truncating="post")

X_train = to_pad(X_train_texts)
X_val   = to_pad(X_val_texts)
X_test  = to_pad(X_test_texts)

y_train = to_categorical(y_train_ids, num_classes=num_classes)
y_val   = to_categorical(y_val_ids,   num_classes=num_classes)
y_test  = to_categorical(y_test_ids,  num_classes=num_classes)

vocab_size = min(NUM_WORDS, len(tokenizer.word_index) + 1)

def compute_class_weights(y_int: np.ndarray, n_classes: int):
    n = len(y_int); return {j: (n / (n_classes * max(1, np.sum(y_int == j)))) for j in range(n_classes)}
class_weights = compute_class_weights(y_train_ids, num_classes)

def load_embeddings(path: str, word_index: dict, dim: int, vs: int) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Embedding file not found: {path}")
    emb = np.random.uniform(-0.05, 0.05, (vs, dim)).astype(np.float32)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip().split()
        try: int(first[0]); int(first[1])
        except:                                   # first line is a vector
            if len(first) == dim + 1 and first[0] in word_index:
                i = word_index[first[0]]
                if i < vs: emb[i] = np.asarray(first[1:], dtype="float32")
        for line in f:
            parts = line.rstrip().split()
            if len(parts) != dim + 1: continue
            w = parts[0]; i = word_index.get(w)
            if i is not None and i < vs:
                emb[i] = np.asarray(parts[1:], dtype="float32")
    emb[0] = 0.0                                   # pad row
    oov_i = word_index.get(OOV_TOKEN)
    if oov_i is not None and oov_i < vs:
        emb[oov_i] = emb[1:].mean(axis=0)
    return emb

embedding_matrix = load_embeddings(EMB_PATH, tokenizer.word_index, EMBED_DIM, vocab_size)

class SimpleAttention(Layer):
    def __init__(self, **kw): super().__init__(**kw); self.supports_masking = True
    def build(self, input_shape):
        self.W = self.add_weight(name="att_w", shape=(int(input_shape[-1]), 1),
                                 initializer="glorot_uniform", trainable=True)
    def call(self, inputs, mask=None):
        scores = tf.matmul(inputs, self.W)                 # (B,T,1)
        if mask is not None:
            m = tf.cast(mask, tf.float32)[..., None]       # (B,T,1)
            scores += (1.0 - m) * -1e9
        w = tf.nn.softmax(scores, axis=1)                  # (B,T,1)
        return tf.reduce_sum(inputs * w, axis=1)           # (B,F)
    def compute_mask(self, inputs, mask=None): return None # stop mask propagation

# -------------------- Model --------------------
def build_bilstm_attention():
    inp = Input(shape=(MAXLEN,))
    x = Embedding(vocab_size, EMBED_DIM, weights=[embedding_matrix],
                  mask_zero=True, trainable=True, name="embed")(inp)
    x = SpatialDropout1D(0.25)(x)
    x = Bidirectional(LSTM(80, return_sequences=True))(x)
    x = SimpleAttention()(x)
    x = Dense(96, activation="relu", kernel_regularizer=l2(L2_STRENGTH))(x)
    x = Dropout(0.5)(x)
    x = Dense(48, activation="relu", kernel_regularizer=l2(L2_STRENGTH))(x)
    x = Dropout(0.4)(x)
    out = Dense(num_classes, activation="softmax")(x)
    return Model(inp, out, name="BiLSTM_Attention")

def compile_model(m: tf.keras.Model, lr: float):
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.03),
              metrics=["accuracy"])
    return m

def train_model(model: tf.keras.Model, name: str):
    ckpt_path = f"best_{name.replace(' ', '_').lower()}.keras"

    model.get_layer("embed").trainable = False
    compile_model(model, lr=1e-3)
    cb1 = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, mode="min", verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, mode="min", verbose=1),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, mode="min", verbose=1),
    ]
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=FREEZE_EPOCHS, batch_size=BATCH_SIZE,
              class_weight=class_weights, callbacks=cb1, verbose=2)

    model.get_layer("embed").trainable = True
    compile_model(model, lr=1e-4)
    cb2 = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, mode="min", verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, mode="min", verbose=1),
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, mode="min", verbose=1),
    ]
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                     epochs=EPOCHS, batch_size=BATCH_SIZE,
                     class_weight=class_weights, callbacks=cb2, verbose=2)

    if os.path.exists(ckpt_path):
        model = tf.keras.models.load_model(ckpt_path, custom_objects={"SimpleAttention": SimpleAttention})
    return model, hist

def evaluate(model: tf.keras.Model, history, name: str):
    y_pred_ids = np.argmax(model.predict(X_test, batch_size=BATCH_SIZE, verbose=0), axis=1)
    y_true_ids = y_test_ids

    acc  = accuracy_score(y_true_ids, y_pred_ids)
    prec = precision_score(y_true_ids, y_pred_ids, average="macro", zero_division=0)
    rec  = recall_score(y_true_ids, y_pred_ids, average="macro", zero_division=0)
    f1   = f1_score(y_true_ids, y_pred_ids, average="macro", zero_division=0)

    print(f"\n{name} — Test Acc: {acc:.4f} | Macro P/R/F1: {prec:.4f}/{rec:.4f}/{f1:.4f}\n")
    print(classification_report(y_true_ids, y_pred_ids, target_names=[str(id2label[i]) for i in range(num_classes)], digits=4))

    labels_sorted = np.unique(np.concatenate([y_true_ids, y_pred_ids]))
    cm = confusion_matrix(y_true_ids, y_pred_ids, labels=labels_sorted)

    safe = name.replace(" ", "_").lower()

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels_sorted, yticklabels=labels_sorted)
    plt.title(f"{name} — Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    save_fig(f"{safe}_confusion_matrix.png")

    plt.figure()
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Val")
    plt.title(f"{name} — Accuracy"); plt.legend(); plt.tight_layout()
    save_fig(f"{safe}_accuracy.png")

    plt.figure()
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Val")
    plt.title(f"{name} — Loss"); plt.legend(); plt.tight_layout()
    save_fig(f"{safe}_loss.png")

    return {"Model": name, "Accuracy": round(acc, 4), "Precision": round(prec, 4),
            "Recall": round(rec, 4), "F1-score": round(f1, 4)}

# -------------------- Run --------------------
tf.keras.backend.clear_session(); gc.collect()

model = build_bilstm_attention()
model, hist = train_model(model, "BiLSTM + Attention")
res = evaluate(model, hist, "BiLSTM + Attention")

pd.DataFrame([res]).to_csv("bilstm_attention_results.csv", index=False)
print("\nSaved results to 'bilstm_attention_results.csv'")
print(res)