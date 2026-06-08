import cv2
import numpy as np
import torch
import joblib
import torch.nn as nn
import torch.nn.functional as F
from fpdf import FPDF
import tempfile
import base64
import os
from os.path import join
from flask import Flask, request, jsonify, send_file, render_template

app = Flask(__name__)

# =====================================================
#   PATH CONFIGURATION
# =====================================================
dataset_path    = './datasets'
svd_data_path   = './models/svd_components.joblib'
model_path      = './models/emnist_svd_model_epoch_300.pth'
mapping_filepath = join(dataset_path, 'emnist-balanced-mapping.txt')

def load_emnist_mapping(filepath):
    mapping = {}
    try:
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    mapping[int(parts[0])] = chr(int(parts[1]))
    except FileNotFoundError:
        print(f"[WARNING] Mapping file tidak ditemukan: {filepath}")
    return mapping

emnist_mapping = load_emnist_mapping(mapping_filepath)

# =====================================================
#   Model Architecture
# =====================================================
class DataTransform(nn.Module):
    def __init__(self, mean_tensor, transform_matrix):
        super().__init__()
        self.register_buffer('x_mean', mean_tensor)
        self.register_buffer('transform_matrix', transform_matrix)

    def forward(self, x):
        return torch.matmul(x - self.x_mean, self.transform_matrix)

class EMNISTModel(nn.Module):
    def __init__(self, mean_tensor, transform_matrix):
        super().__init__()
        self.data_transform = DataTransform(mean_tensor, transform_matrix)
        self.fc1   = nn.Linear(70, 128)
        self.bn1   = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Linear(128, 128)
        self.relu2 = nn.ReLU()
        self.fc3   = nn.Linear(128, 64)
        self.relu3 = nn.ReLU()
        self.fc4   = nn.Linear(64, 64)
        self.bn4   = nn.BatchNorm1d(64)
        self.relu4 = nn.ReLU()
        self.fc5   = nn.Linear(64, 47)

    def forward(self, x):
        x = self.data_transform(x)
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.fc2(x))
        x = self.relu3(self.fc3(x))
        x = self.relu4(self.bn4(self.fc4(x)))
        return self.fc5(x)

_model_cache = None

def load_model():
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    device = torch.device("cpu")
    try:
        svd_data = joblib.load(svd_data_path)
        mean_tensor = torch.tensor(svd_data['mean'], dtype=torch.float32)
        transform_matrix_tensor = torch.tensor(svd_data['U_sub'], dtype=torch.float32)

        model = EMNISTModel(mean_tensor, transform_matrix_tensor).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        _model_cache = (model, device)
        print("[INFO] Model berhasil dimuat.")
    except Exception as e:
        print(f"[ERROR] Gagal memuat model: {e}")
        _model_cache = (None, device)
    return _model_cache

# =====================================================
#      Image Processing & Prediction
# =====================================================
def process_and_predict(image_bytes, model, device):
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Gambar tidak dapat dibaca.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    #----- SEGMENTASI -----

    # Binerisasi 
    _, binary_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Deteksi Tepi Sobel
    sobelx         = cv2.Sobel(binary_mask, cv2.CV_64F, 1, 0, ksize=3)
    sobely         = cv2.Sobel(binary_mask, cv2.CV_64F, 0, 1, ksize=3)
    sobel_combined = cv2.magnitude(sobelx, sobely)
    sobel_combined = np.uint8(np.absolute(sobel_combined))

    kernel_close = np.ones((3, 3), np.uint8)
    closed_sobel = cv2.morphologyEx(sobel_combined, cv2.MORPH_CLOSE, kernel_close)

    # Filling
    filled_image = np.zeros_like(closed_sobel)
    # Masukkan closed_sobel sebagai sumber gambar, bukan dilated
    contours_for_filling, _ = cv2.findContours(closed_sobel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled_image, contours_for_filling, -1, (255), thickness=cv2.FILLED)

    # Deteksi Bounding Box dari hasil filling
    contours, _ = cv2.findContours(filled_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boundingBoxes = [cv2.boundingRect(c) for c in contours]

    # Filter ukuran kotak normal
    valid_boxes = []
    for x, y, w, h in boundingBoxes:
        if w > 10 and h > 15:
            valid_boxes.append((x, y, w, h))

    results = []
    
    if len(valid_boxes) > 0:
        valid_boxes.sort(key=lambda b: b[0])

        for x, y, w, h in valid_boxes:
            char_img_gray = gray[y:y+h, x:x+w]
            _, char_img_thresh = cv2.threshold(char_img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Padding
            max_side = max(w, h)
            top    = (max_side - h) // 2
            bottom = max_side - h - top
            left   = (max_side - w) // 2
            right  = max_side - w - left
            
            # Padding menjadi persegi + batas pinggir 4 piksel
            char_img_square = cv2.copyMakeBorder(char_img_thresh, top + 4, bottom + 4, left + 4, right + 4, cv2.BORDER_CONSTANT, value=0)
            
            # Resize ke 28x28
            resized = cv2.resize(char_img_square, (28, 28), interpolation=cv2.INTER_AREA)
            
            flattened_img   = resized.flatten()
            normalized      = flattened_img.astype(np.float32) / 255.0
            input_tensor    = torch.tensor(normalized).unsqueeze(0).to(device)

            with torch.no_grad():
                output        = model(input_tensor)
                probabilities = F.softmax(output, dim=1)
                
                max_prob, predicted_idx = torch.max(probabilities, 1)

                pred_char = emnist_mapping.get(predicted_idx.item(), '?')
                conf      = max_prob.item() * 100

                results.append({
                    'char':       pred_char,
                    'confidence': round(conf, 2),
                    'bbox':       {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)}
                })

    _, buffer = cv2.imencode('.png', img)
    img_b64   = base64.b64encode(buffer).decode('utf-8')

    return img_b64, results

# =====================================================
#   PDF & Flask Routes
# =====================================================
def create_pdf_report(results):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Laporan Pengenalan Pola Huruf Tulisan Tangan", ln=True, align='C')
    pdf.set_font("Arial", 'I', 11)
    pdf.cell(200, 10, txt="Sistem Inferensi Reduksi Dimensi SVD & FCNN", ln=True, align='C')
    pdf.ln(10)
    predicted_word = "".join([res['char'] for res in results])
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt=f"Hasil Prediksi Sistem: {predicted_word}", ln=True)
    pdf.ln(5)
    pdf.set_font("Arial", '', 12)
    pdf.cell(200, 10, txt="Rincian Akurasi Probabilitas per Karakter:", ln=True)
    for i, res in enumerate(results):
        txt = f"Karakter ke-{i+1} : [{res['char']}] -> Confidence Level: {res['confidence']:.2f}%"
        pdf.cell(200, 10, txt=txt, ln=True)
    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
    pdf.output(temp_pdf.name)
    return temp_pdf.name

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files: return jsonify({'error': 'Tidak ada file gambar.'}), 400
    file = request.files['image']
    image_bytes = file.read()
    if not image_bytes: return jsonify({'error': 'File gambar kosong.'}), 400

    model, device = load_model()
    if model is None: return jsonify({'error': 'Model belum siap.'}), 500

    try:
        img_b64, results = process_and_predict(image_bytes, model, device)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    if not results:
        return jsonify({'image': img_b64, 'results': [], 'word': '', 'message': 'Tidak ada karakter.'})

    predicted_word = "".join([r['char'] for r in results])
    return jsonify({'image': img_b64, 'results': results, 'word': predicted_word})

@app.route('/download-pdf', methods=['POST'])
def download_pdf():
    results = request.get_json().get('results', [])
    if not results: return jsonify({'error': 'Tidak ada hasil untuk dibuat PDF.'}), 400
    try:
        pdf_path = create_pdf_report(results)
        return send_file(pdf_path, mimetype='application/pdf', as_attachment=True, download_name='laporan.pdf')
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)