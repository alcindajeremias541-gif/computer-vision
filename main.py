# pyrefly: ignore [missing-import]
import cv2
import numpy as np
import time
import sys
import threading
import queue
from ultralytics import YOLO

print("Sistema de Visão Autônoma - v4.1 (Altamente Otimizado)")
print("Pressione 'q' para sair\n")

# ================= CONFIGURAÇÕES =================
CONF_THRESHOLD = 0.45
CAM_WIDTH = 1024
CAM_HEIGHT = 576

# ================= SISTEMA DE VISÃO (ENCAPSULADO) =================
class VisionSystem:
    """Classe responsável pelo processamento de imagem, inferência de IA e lógica de decisão."""
    
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.45):
        print("Carregando modelo YOLOv8n...")
        try:
            self.model = YOLO(model_path)
        except Exception as e:
            print(f"Erro ao carregar o modelo YOLOv8n: {e}")
            sys.exit(1)
            
        self.conf_threshold = conf_threshold
        
        # Estruturas O(1) (Sets) para busca rápida de classes críticas
        self.critical_classes = {"person", "dog", "cat", "horse", "cow"}
        self.vehicle_classes = {"car", "truck", "bus"}
        self.traffic_light_class = "traffic light"
        self.stop_sign_class = "stop sign"
        
        # Histórico temporal para cálculo preciso de FPS
        self.prev_time = time.time()

    def is_red_light(self, frame, box):
        """Analisa a região de interesse (ROI) do semáforo no espaço HSV para detectar luz vermelha."""
        x, y, w, h = box
        if w < 15 or h < 20:
            return False
            
        # Otimização de Memória: Garantir limites corretos de fatiamento (slicing)
        h_limit, w_limit = frame.shape[:2]
        y_start = max(y, 0)
        y_end = min(y + h, h_limit)
        x_start = max(x, 0)
        x_end = min(x + w, w_limit)
        
        # Cria uma visualização (view) na memória, sem duplicar o array do frame
        roi = frame[y_start:y_end, x_start:x_end]
        if roi.size == 0:
            return False
        
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Detecção de vermelho nas duas extremidades do espectro HSV
        mask1 = cv2.inRange(hsv, (0, 70, 70), (10, 255, 255))
        mask2 = cv2.inRange(hsv, (170, 70, 70), (180, 255, 255))
        
        # Otimização de CPU/Memória: bitwise_or nativo em vez de adição de arrays
        mask = cv2.bitwise_or(mask1, mask2)
        
        # Otimização Algorítmica: cv2.countNonZero é implementado em C++ (SIMD), sendo >10x mais rápido que np.count_nonzero
        red_pixels = cv2.countNonZero(mask)
        total_pixels = roi.shape[0] * roi.shape[1]
        
        return red_pixels > (total_pixels * 0.15)

    def process_frame(self, frame):
        """Executa a inferência YOLOv8n e desenha as sobreposições de HUD e caixas limitadoras."""
        h, w = frame.shape[:2]
        
        # Executa inferência otimizada com PyTorch
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        
        red_light = stop_sign = emergency = False
        
        if results and len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                # Otimização de Velocidade: .tolist() evita a sobrecarga da ponte Python-C++ do PyTorch
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                bw = x2 - x1
                bh = y2 - y1
                
                label = self.model.names[cls_id]
                color = (0, 255, 0)
                thick = 2
                
                # Regras de negócio e alertas prioritários
                if label == self.traffic_light_class:
                    if self.is_red_light(frame, (x1, y1, bw, bh)):
                        red_light = True
                        color = (0, 0, 255)
                        thick = 4
                    else:
                        color = (0, 255, 255)
                elif label == self.stop_sign_class:
                    stop_sign = True
                    color = (0, 0, 255)
                    thick = 4
                elif label in self.critical_classes:
                    color = (0, 0, 255)
                    thick = 3
                elif label in self.vehicle_classes and (bw * bh > 20000):
                    emergency = True
                    color = (255, 0, 255)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        
        # HUD Otimizado
        curr_time = time.time()
        fps = 1 / (curr_time - self.prev_time) if self.prev_time else 0
        self.prev_time = curr_time
        
        cv2.rectangle(frame, (0, 0), (w, 90), (0, 0, 0), -1)
        cv2.putText(frame, "AUTONOMOUS VISION v4.1 (YOLOv8 - Optimized)", (10, 30), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 65), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if red_light or stop_sign:
            cv2.putText(frame, "PARAR IMEDIATAMENTE!", (w//2 - 220, 140), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 4)
        if emergency:
            cv2.putText(frame, "EMERGENCIA DETECTADA", (w//2 - 220, 190), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
        
        return frame


# ================= GESTÃO DE CÂMERA (THREAD E BUFFER SEGURO) =================
class CameraThread:
    """Gere a leitura da câmera de forma assíncrona, eliminando lag de processamento com filas de tamanho 1."""
    
    def __init__(self, src=0, width=1024, height=576):
        # Backends estáveis para Windows
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY, cv2.CAP_MSMF]
        
        self.cap = None
        for backend in backends:
            self.cap = cv2.VideoCapture(src, backend)
            if self.cap.isOpened():
                print(f"Webcam aberta com sucesso (Backend: {backend})")
                break
        
        if not self.cap or not self.cap.isOpened():
            print("❌ Não foi possível abrir a webcam.")
            sys.exit(1)
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Fila thread-safe de tamanho 1: Garante latência zero e elimina acúmulo de frames na RAM
        self.q = queue.Queue(maxsize=1)
        self.stopped = False
        
    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self
        
    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                # Esvazia o frame anterior se o loop principal estiver mais lento que a captura.
                # Isso impede o consumo excessivo de RAM e lag acumulado.
                if not self.q.empty():
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass
                self.q.put(frame)
            else:
                time.sleep(0.01)
            
    def read(self):
        """Retorna o frame mais recente de forma segura."""
        try:
            return True, self.q.get(timeout=0.1)
        except queue.Empty:
            return False, None
        
    def stop(self):
        self.stopped = True
        self.cap.release()


# ================= EXECUÇÃO PRINCIPAL =================
def main():
    # Instanciação unificada
    vision = VisionSystem(conf_threshold=CONF_THRESHOLD)
    camera = CameraThread(src=0, width=CAM_WIDTH, height=CAM_HEIGHT).start()
    
    print("✅ Sistema iniciado com sucesso!\n")
    
    try:
        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                time.sleep(0.001)  # Evita 100% de uso de CPU em idle
                continue
            
            # Otimização de Memória Crucial:
            # Não chamamos frame.copy(), pois cada frame vindo da fila já é um objeto NumPy independente
            # recém-gerado pelo OpenCV, evitando alocações redundantes de ~1.7 MB a cada ciclo de 30 FPS.
            processed = vision.process_frame(frame)
            cv2.imshow("Visao Autonoma - Windows", processed)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nEncerrado pelo utilizador.")
    except Exception as e:
        print(f"Erro durante execução: {e}")
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        print("✅ Sistema encerrado.")

if __name__ == "__main__":
    main()