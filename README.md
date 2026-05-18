# Sistema de Visão Computacional para Carros Autônomos (v4.1)

Um sistema de **percepção e visão computacional em tempo real** desenvolvido em Python com OpenCV e YOLOv8n. O projeto simula componentes críticos de perceção de um veículo autônomo com foco em altíssima eficiência e latência zero.

---

## Funcionalidades

- **Detecção de Objetos em Tempo Real (YOLOv8n):**
  - Peões e Animais (classes críticas como cães, gatos, cavalos, vacas).
  - Veículos (carros, camiões, autocarros).
  - Placas de STOP.
  - Semáforos.
- **Reconhecimento Inteligente de Sinalização:**
  - Semáforos com detecção inteligente de luz vermelha usando heurística HSV otimizada.
  - Alertas prioritários visuais no HUD (Head-Up Display) de paragem imediata.
- **Detecção de Veículos de Emergência:**
  - Identificação de veículos de emergência por proximidade e dimensão relativa na imagem.
- **Otimização de Arquitetura e Hardware:**
  - **Thread de Captura Assíncrona:** Execução paralela para aquisição de frames.
  - **Fila com Latência Zero:** Uso de `queue.Queue(maxsize=1)` para descartar frames antigos em tempo de execução, garantindo que o sistema trabalhe sempre com o frame mais recente sem acumular lag ou consumir RAM excessiva.
  - **Zero-Copy Memory:** Transmissão de frames livre de alocações redundantes (removido `frame.copy()`).
  - **C-Level Performance:** Processamento de máscaras binárias otimizado via `cv2.countNonZero` (SIMD em C++) em vez de `np.count_nonzero` (mais de 10x mais rápido).

---

## Tecnologias Utilizadas

- **Python 3.8+**
- **OpenCV** (Processamento de imagem e interface de visualização)
- **Ultralytics YOLOv8n** (Inferência de IA rápida e leve)
- **PyTorch** (Backend de deep learning do YOLOv8)
- **NumPy** (Manipulação de matrizes)
- **Multi-threading & Filas** (Sincronização assíncrona)

---

## Estrutura do Projeto

```text
computer-vision-main/
├── main.py                    # Código-fonte principal otimizado (OOP)
├── README.md                  # Documentação do projeto
└── relatorio_avaliacao.md     # Informacoes sobre o projeto
```

---

## Requisitos para execução

### 1. Instalar as Dependências

Instale os pacotes necessários utilizando o `pip`:

```bash
pip install opencv-python numpy ultralytics
```

### 2. Executar o Projeto

Inicie a aplicação principal:

```bash
python main.py
```

> **Nota:** Na primeira vez que executar o sistema, o YOLOv8 irá transferir de forma automática o ficheiro de pesos oficial `yolov8n.pt` (~6MB) diretamente para a diretoria do projeto.

### 3. Encerrar a simulacao

Pressione a tecla **`Q`** na janela de visualização do OpenCV para encerrar a simulacao.

---


