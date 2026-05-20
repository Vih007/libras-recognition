import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
import time

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

actions         = np.array(['oi', 'tudoBem', 'boaNoite'])
sequence_length = 60
threshold       = 0.7

model     = tf.keras.models.load_model('melhor_modelo.h5')
norm_mean = np.load('norm_mean.npy')
norm_std  = np.load('norm_std.npy')

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR), results

def extract_keypoints(results):
    pose = (np.array([[r.x, r.y, r.z, r.visibility]
                       for r in results.pose_landmarks.landmark]).flatten()
            if results.pose_landmarks else np.zeros(33*4))
    face = (np.array([[r.x, r.y, r.z]
                       for r in results.face_landmarks.landmark]).flatten()
            if results.face_landmarks else np.zeros(468*3))

    # ── Correção do espelho da webcam ──────────────────────────────────────────
    # A webcam espelha a imagem, então o MediaPipe inverte as mãos.
    # Trocamos lh e rh intencionalmente para corrigir isso.
    lh = (np.array([[r.x, r.y, r.z]
                     for r in results.right_hand_landmarks.landmark]).flatten()
          if results.right_hand_landmarks else np.zeros(21*3))
    rh = (np.array([[r.x, r.y, r.z]
                     for r in results.left_hand_landmarks.landmark]).flatten()
          if results.left_hand_landmarks else np.zeros(21*3))

    return np.concatenate([pose, face, lh, rh])

cap      = cv2.VideoCapture(0)
sequence = []
cooldown = 0

# Controle de exibição do sinal detectado
display_word      = ""
display_until     = 0   # timestamp até quando mostrar a palavra
DISPLAY_SECONDS   = 2.5 # quanto tempo a palavra fica na tela

with mp_holistic.Holistic(min_detection_confidence=0.5,
                           min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Espelha o frame para ficar mais intuitivo
        frame = cv2.flip(frame, 1)

        image, results = mediapipe_detection(frame, holistic)

        # Desenha landmarks das mãos
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks,
                                   mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks,
                                   mp_holistic.HAND_CONNECTIONS)

        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-sequence_length:]

        # Barra de progresso
        progress = int((len(sequence) / sequence_length) * 640)
        cv2.rectangle(image, (0, 60), (progress, 75), (0, 200, 0), -1)

        if len(sequence) == sequence_length:
            X_input = np.array(sequence, dtype=np.float32)
            X_input = (X_input - norm_mean[0]) / norm_std[0]

            res        = model.predict(np.expand_dims(X_input, axis=0), verbose=0)[0]
            confidence = res[np.argmax(res)]
            action     = actions[np.argmax(res)]

            # Percentuais de cada classe
            for i, (act, prob) in enumerate(zip(actions, res)):
                color = (0, 255, 0) if i == np.argmax(res) else (200, 200, 200)
                cv2.putText(image, f"{act}: {prob*100:.1f}%",
                            (10, 110 + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if confidence > threshold and cooldown == 0:
                display_word  = action
                display_until = time.time() + DISPLAY_SECONDS
                cooldown      = 30

        if cooldown > 0:
            cooldown -= 1

        # Exibe a palavra detectada por DISPLAY_SECONDS e depois some
        now = time.time()
        if display_word and now < display_until:
            # Fundo laranja no topo
            cv2.rectangle(image, (0, 0), (640, 55), (245, 117, 16), -1)
            cv2.putText(image, display_word, (3, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)

            # Barra de tempo restante (vai diminuindo)
            remaining = (display_until - now) / DISPLAY_SECONDS
            cv2.rectangle(image, (0, 55), (int(640 * remaining), 60),
                          (245, 117, 16), -1)
        else:
            display_word = ""
            # Fundo cinza quando não há palavra
            cv2.rectangle(image, (0, 0), (640, 55), (80, 80, 80), -1)
            cv2.putText(image, "Aguardando sinal...", (3, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)

        cv2.imshow('Libras Recognition', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()