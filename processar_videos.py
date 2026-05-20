import os
import numpy as np
import cv2
import mediapipe as mp
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score, classification_report, multilabel_confusion_matrix

# ── Configurações ──────────────────────────────────────────────────────────────
VIDEO_PATH      = 'Videos_Externos'
DATA_PATH       = 'MP_Data'          # onde salvar os .npy extraídos
actions         = np.array(['oi', 'tudoBem', 'boaNoite'])
sequence_length = 60
label_map       = {label: num for num, label in enumerate(actions)}

mp_holistic = mp.solutions.holistic

# ── Funções de extração ────────────────────────────────────────────────────────
def extract_keypoints(results):
    pose = (np.array([[r.x, r.y, r.z, r.visibility]
                       for r in results.pose_landmarks.landmark]).flatten()
            if results.pose_landmarks else np.zeros(33*4))
    face = (np.array([[r.x, r.y, r.z]
                       for r in results.face_landmarks.landmark]).flatten()
            if results.face_landmarks else np.zeros(468*3))
    lh   = (np.array([[r.x, r.y, r.z]
                       for r in results.left_hand_landmarks.landmark]).flatten()
            if results.left_hand_landmarks else np.zeros(21*3))
    rh   = (np.array([[r.x, r.y, r.z]
                       for r in results.right_hand_landmarks.landmark]).flatten()
            if results.right_hand_landmarks else np.zeros(21*3))
    return np.concatenate([pose, face, lh, rh])

def extract_frames_from_video(video_path, n_frames=60):
    """Extrai exatamente n_frames igualmente espaçados do vídeo."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()

    if len(frames) < n_frames:
        return None
    return frames

# ── Passo 1: Extrair keypoints dos vídeos e salvar em .npy ────────────────────
print("=" * 50)
print("PASSO 1: Extraindo keypoints dos vídeos...")
print("=" * 50)

os.makedirs(DATA_PATH, exist_ok=True)

with mp_holistic.Holistic(min_detection_confidence=0.5,
                           min_tracking_confidence=0.5) as holistic:
    for action in actions:
        video_folder = os.path.join(VIDEO_PATH, action)
        if not os.path.exists(video_folder):
            print(f"[AVISO] Pasta não encontrada: {video_folder}")
            continue

        videos = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]
        print(f"\nAção '{action}': {len(videos)} vídeos")

        for i, video_file in enumerate(sorted(videos)):
            video_path = os.path.join(video_folder, video_file)
            save_folder = os.path.join(DATA_PATH, action, str(i))

            # Pula se já foi extraído
            if os.path.exists(os.path.join(save_folder, f"{sequence_length-1}.npy")):
                continue

            os.makedirs(save_folder, exist_ok=True)
            frames = extract_frames_from_video(video_path, sequence_length)

            if frames is None:
                print(f"  [ERRO] Vídeo inválido: {video_file}")
                continue

            for frame_num, frame in enumerate(frames):
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = holistic.process(image)
                image.flags.writeable = True

                keypoints = extract_keypoints(results)
                np.save(os.path.join(save_folder, f"{frame_num}.npy"), keypoints)

            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(videos)} vídeos processados...")

print("\nExtração concluída!")

# ── Passo 2: Carregar os .npy e treinar ───────────────────────────────────────
print("\n" + "=" * 50)
print("PASSO 2: Carregando dados e treinando...")
print("=" * 50)

sequences, labels = [], []
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        continue

    folders = sorted([d for d in os.listdir(action_path)
                      if os.path.isdir(os.path.join(action_path, d))],
                     key=lambda x: int(x))

    for folder in folders:
        window = []
        valid = True
        for frame_num in range(sequence_length):
            npy = os.path.join(DATA_PATH, action, folder, f"{frame_num}.npy")
            if not os.path.exists(npy):
                valid = False
                break
            window.append(np.load(npy))
        if valid:
            sequences.append(window)
            labels.append(label_map[action])

    print(f"Ação '{action}': {len(folders)} amostras carregadas")

print(f"\nTotal: {len(sequences)} amostras")

X = np.array(sequences, dtype=np.float32)
y = to_categorical(labels).astype(int)

X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

mean = X.mean(axis=(0, 1), keepdims=True)
std  = X.std(axis=(0, 1),  keepdims=True) + 1e-8
X    = (X - mean) / std
np.save('norm_mean.npy', mean)
np.save('norm_std.npy',  std)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Treino: {len(X_train)} | Teste: {len(X_test)}")

# ── Modelo ─────────────────────────────────────────────────────────────────────
model = Sequential([
    LSTM(64,  return_sequences=True,  activation='tanh',
         input_shape=(sequence_length, 1662)),
    Dropout(0.3),
    LSTM(128, return_sequences=True,  activation='tanh'),
    Dropout(0.3),
    LSTM(64,  return_sequences=False, activation='tanh'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(actions.shape[0], activation='softmax'),
])

model.compile(
    optimizer=Adam(learning_rate=1e-4, clipnorm=1.0),
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)
model.summary()

callbacks = [
    EarlyStopping(monitor='val_categorical_accuracy', patience=30,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10,
                      min_lr=1e-6, verbose=1),
    ModelCheckpoint('melhor_modelo.h5', monitor='val_categorical_accuracy',
                    save_best_only=True, verbose=1),
]

print("\nIniciando treinamento...")
model.fit(X_train, y_train, epochs=200, batch_size=16,
          validation_data=(X_test, y_test), callbacks=callbacks)

model.save('action_recognition_model.h5')
print("Modelo salvo!")

# ── Avaliação ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 40)
print("AVALIAÇÃO DO MODELO")
print("=" * 40)

res   = model.predict(X_test)
ytrue = np.argmax(y_test, axis=1)
yhat  = np.argmax(res,    axis=1)

print(f"\nAcurácia Geral: {accuracy_score(ytrue, yhat)*100:.2f}%\n")
print(classification_report(ytrue, yhat, target_names=actions))