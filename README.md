# 🤟 Reconhecimento de Libras em Tempo Real

Sistema de reconhecimento de Língua Brasileira de Sinais (Libras) utilizando MediaPipe e redes neurais LSTM, com foco em auxiliar a comunicação de pessoas surdas.

---

## 📋 Sobre o Projeto

O sistema captura gestos pela webcam em tempo real, extrai pontos-chave do corpo e das mãos com MediaPipe Holistic, e classifica os sinais utilizando um modelo LSTM treinado com vídeos reais de Libras.

**Sinais reconhecidos atualmente:**
- 👋 Oi
- 👍 Tudo Bem
- 🌙 Boa Noite

**Acurácia do modelo:** 86.67%

---

## 🗂️ Estrutura esperada do projeto

```
libras/
├── app.py                  # Reconhecimento em tempo real
├── processar_videos.py     # Extração de keypoints e treinamento
├── Videos_Externos/        # Vídeos de treinamento (não incluídos)
│   ├── oi/
│   │   ├── oi (1).mp4
│   │   └── ...
│   ├── tudoBem/
│   └── boaNoite/
├── melhor_modelo.h5        # Modelo treinado (gerado após treinar)
├── norm_mean.npy           # Parâmetros de normalização (gerados)
├── norm_std.npy            # Parâmetros de normalização (gerados)
└── requirements.txt
```

---

## ⚙️ Instalação

> Este projeto foi desenvolvido utilizando **Anaconda** com Python 3.10. Recomendamos usar o mesmo ambiente para evitar conflitos de dependências.

**1. Clone o repositório:**
```bash
git clone https://github.com/Vih007/libras-recognition.git
cd libras-recognition
```

**2. Crie um ambiente Anaconda:**
```bash
conda create -n libras python=3.10
conda activate libras
```

**3. Instale as dependências:**
```bash
pip install -r requirements.txt
```

> ⚠️ Sempre ative o ambiente `libras` antes de rodar qualquer script:
> ```bash
> conda activate libras
> ```

---

## 🚀 Como usar

### Passo 1 — Prepare os vídeos de treinamento

Organize seus vídeos na pasta `Videos_Externos/` com uma subpasta por sinal:

```
Videos_Externos/
├── oi/
│   ├── oi (1).mp4
│   ├── oi (2).mp4
│   └── ...
├── tudoBem/
│   └── ...
└── boaNoite/
    └── ...
```

> Recomendado: mínimo de 50 vídeos por sinal para boa acurácia.

### Passo 2 — Treine o modelo

```bash
python processar_videos.py
```

Esse script irá:
1. Extrair os keypoints de todos os vídeos com MediaPipe (pode demorar alguns minutos)
2. Treinar a rede neural LSTM
3. Salvar o modelo como `melhor_modelo.h5`

### Passo 3 — Execute o reconhecimento em tempo real

```bash
python app.py
```

- A webcam será aberta automaticamente
- Realize o sinal em frente à câmera
- O sinal reconhecido aparecerá na tela por 2.5 segundos
- Pressione **Q** para sair

---

## 🧠 Como funciona

```
Webcam → MediaPipe Holistic → Extração de Keypoints → Buffer de 60 frames → LSTM → Sinal reconhecido
```

1. **MediaPipe Holistic** detecta 543 pontos do corpo (pose, rosto, mãos)
2. Os keypoints são normalizados e acumulados em um buffer de 60 frames
3. A rede **LSTM** analisa o movimento ao longo do tempo e classifica o sinal
4. Se a confiança for maior que 70%, o sinal é exibido na tela

---

## 📦 Dependências

```
tensorflow
mediapipe
opencv-python
scikit-learn
numpy
```

---

## 📊 Resultados

| Sinal     | Precisão | Recall | F1-Score |
|-----------|----------|--------|----------|
| oi        | 82%      | 90%    | 86%      |
| tudoBem   | 89%      | 85%    | 87%      |
| boaNoite  | 89%      | 85%    | 87%      |
| **Geral** | **87%**  | **87%**| **87%**  |

---

## 🔮 Próximos passos

- [ ] Adicionar mais sinais (Bom Dia, Obrigado, Por Favor...)
- [ ] Aumentar o dataset para mais de 150 vídeos por sinal
- [ ] Criar interface gráfica mais amigável
- [ ] Adicionar síntese de voz para falar o sinal reconhecido

