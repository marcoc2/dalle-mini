import os
import sys

# Set environment variables for high performance downloading and CPU/GPU setup
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "1200"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "120"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# Monkeypatch transformers to avoid importing broken PyTorch
import transformers.utils.import_utils as import_utils
import_utils._torch_available = False
import_utils._torch_fx_available = False
import_utils.is_torch_available = lambda: False
import_utils.is_torch_fx_available = lambda: False

# Monkeypatch JAX compatibility layer for legacy Flax/dalle-mini on JAX 0.4.x
import jax
import jax.core as jax_core
jax.ShapedArray = jax_core.ShapedArray

import jax.experimental.pjit as pjit
import jax.sharding as sharding
pjit.PartitionSpec = sharding.PartitionSpec

import jax.experimental
jax.experimental.PartitionSpec = sharding.PartitionSpec

import jax.numpy as jnp
jnp.DeviceArray = jax.Array

import numpy as np
import random
from functools import partial

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QProgressBar, QLabel, QGridLayout,
    QScrollArea, QFrame, QSizePolicy, QStatusBar, QDialog, QFileDialog,
    QComboBox
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon, QPalette, QColor

# ----------------- Worker Threads -----------------

class ModelLoaderWorker(QThread):
    finished = pyqtSignal(object)  # Dict containing model assets and compiled functions
    status = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, model_id="dalle-mini/dalle-mini"):
        super().__init__()
        self.model_id = model_id

    def run(self):
        try:
            self.status.emit("Importando módulos DALL-E...")
            from dalle_mini import DalleBart, DalleBartProcessor
            from vqgan_jax.modeling_flax_vqgan import VQModel
            from flax.jax_utils import replicate

            self.status.emit(f"Carregando processador para {self.model_id}...")
            processor = DalleBartProcessor.from_pretrained(self.model_id)

            self.status.emit(f"Carregando pesos do {self.model_id}...")
            model, params = DalleBart.from_pretrained(
                self.model_id, dtype=jnp.float16, _do_init=False
            )
            params = replicate(params)

            self.status.emit("Carregando pesos do VQGAN (~300 MB)...")
            vqgan, vqgan_params = VQModel.from_pretrained(
                "dalle-mini/vqgan_imagenet_f16_16384", _do_init=False
            )
            vqgan_params = replicate(vqgan_params)

            self.status.emit("Criando funções compiladas do JAX...")
            
            @partial(jax.pmap, axis_name="batch", static_broadcasted_argnums=(3, 4, 5, 6))
            def p_generate(tokenized_prompt, key, params, top_k, top_p, temperature, condition_scale):
                return model.generate(
                    **tokenized_prompt,
                    prng_key=key,
                    params=params,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    condition_scale=condition_scale,
                )

            @partial(jax.pmap, axis_name="batch")
            def p_decode(indices, params):
                return vqgan.decode_code(indices, params=params)

            self.status.emit("Modelos carregados com sucesso!")
            self.finished.emit({
                "model": model,
                "params": params,
                "vqgan": vqgan,
                "vqgan_params": vqgan_params,
                "processor": processor,
                "p_generate": p_generate,
                "p_decode": p_decode,
                "model_id": self.model_id
            })
        except Exception as e:
            self.failed.emit(str(e))


class GenerationWorker(QThread):
    image_generated = pyqtSignal(int, QImage)  # index, QImage
    progress = pyqtSignal(int, str)  # percentage, status_text
    finished = pyqtSignal()
    stopped_signal = pyqtSignal()

    def __init__(self, prompt, model_assets):
        super().__init__()
        self.prompt = prompt
        self.model = model_assets["model"]
        self.params = model_assets["params"]
        self.vqgan_params = model_assets["vqgan_params"]
        self.processor = model_assets["processor"]
        self.p_generate = model_assets["p_generate"]
        self.p_decode = model_assets["p_decode"]
        self._is_running = True

    def stop(self):
        self._is_running = False

    def run(self):
        try:
            from flax.jax_utils import replicate
            from flax.training.common_utils import shard_prng_key

            self.progress.emit(2, "Processando prompt...")
            tokenized_prompts = self.processor([self.prompt])
            tokenized_prompt = replicate(tokenized_prompts)

            # Setup PRNG key
            seed = random.randint(0, 2**32 - 1)
            key = jax.random.PRNGKey(seed)

            # Generate 4 images for the 2x2 grid
            n_predictions = 4
            
            self.progress.emit(5, "Compilando/Iniciando pipeline JAX...")

            for i in range(n_predictions):
                if not self._is_running:
                    self.stopped_signal.emit()
                    return

                pct = int(5 + (i / n_predictions) * 95)
                self.progress.emit(pct, f"Gerando imagem {i+1} de {n_predictions}...")

                # Split key
                key, subkey = jax.random.split(key)

                # Generate image indices
                encoded_images = self.p_generate(
                    tokenized_prompt,
                    shard_prng_key(subkey),
                    self.params,
                    None, None, None, 10.0
                )
                
                # Remove BOS token
                indices = encoded_images.sequences[..., 1:]

                # Decode image indices to pixels
                decoded_images = self.p_decode(indices, self.vqgan_params)
                decoded_images = decoded_images.clip(0.0, 1.0).reshape((-1, 256, 256, 3))

                # Take the first image in batch and convert to QImage
                img_arr = np.asarray(decoded_images[0] * 255, dtype=np.uint8)
                h, w, c = img_arr.shape
                q_img = QImage(img_arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()

                # Emit generated image
                self.image_generated.emit(i, q_img)

            self.progress.emit(100, "Concluído!")
            self.finished.emit()

        except Exception as e:
            self.progress.emit(100, f"Erro: {str(e)}")
            self.finished.emit()


# ----------------- Custom UI Elements -----------------

class ImageCard(QFrame):
    clicked = pyqtSignal(object)  # Emitted with the QImage when the card is clicked

    def __init__(self, index):
        super().__init__()
        self.index = index
        self.setFrameShape(QFrame.StyledPanel)
        self.setLineWidth(1)
        self.setMinimumSize(260, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Style card
        self.setStyleSheet("""
            QFrame {
                background-color: #1e1e2e;
                border: 2px solid #313244;
                border-radius: 8px;
            }
            QFrame:hover {
                border: 2px solid #89b4fa;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Image display label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setScaledContents(False) # Scaled dynamically
        layout.addWidget(self.image_label)

        # Show initial placeholder
        self.show_placeholder()

    def show_placeholder(self):
        # Draw placeholder or text
        self.image_label.setText(f"{self.index + 1}")
        self.image_label.setStyleSheet("color: #45475a; font-size: 24px; font-weight: bold;")
        if hasattr(self, 'q_image'):
            delattr(self, 'q_image')
        self.setCursor(Qt.ArrowCursor)

    def set_image(self, q_image):
        # Clear styling and scale pixmap
        self.image_label.setText("")
        self.q_image = q_image
        self.update_image_size()
        self.setCursor(Qt.PointingHandCursor)

    def update_image_size(self):
        if hasattr(self, 'q_image'):
            # Scale to fit label, maintaining aspect ratio
            size = self.image_label.size()
            # Ensure size is valid
            w = max(size.width(), 200)
            h = max(size.height(), 200)
            pixmap = QPixmap.fromImage(self.q_image).scaled(
                w - 10, h - 10, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.image_label.setPixmap(pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_image_size()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and hasattr(self, 'q_image'):
            self.clicked.emit(self.q_image)
        super().mousePressEvent(event)


class ImagePreviewDialog(QDialog):
    def __init__(self, parent, q_image, prompt_text):
        super().__init__(parent)
        self.q_image = q_image
        self.prompt_text = prompt_text
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("Preview da Imagem Gerada (Zoom 2x)")
        self.setModal(True)
        
        # Style dialog (Catppuccin Mocha theme)
        self.setStyleSheet("""
            QDialog {
                background-color: #11111b;
                border: 2px solid #313244;
                border-radius: 12px;
            }
            QLabel {
                color: #cdd6f4;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QPushButton {
                background-color: #89b4fa;
                color: #11111b;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                font-size: 14px;
                border: none;
            }
            QPushButton:hover {
                background-color: #b4befe;
            }
            QPushButton#btn_close {
                background-color: #313244;
                color: #cdd6f4;
            }
            QPushButton#btn_close:hover {
                background-color: #45475a;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(15)

        # Image view at 2x size: model output is 256x256, so 2x size is 512x512
        self.image_label = QLabel()
        self.image_label.setFixedSize(512, 512)
        self.image_label.setScaledContents(True)
        
        pixmap = QPixmap.fromImage(self.q_image).scaled(
            512, 512, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pixmap)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setCursor(Qt.PointingHandCursor)
        # Close if clicked on the image
        self.image_label.mousePressEvent = lambda event: self.accept()
        layout.addWidget(self.image_label)

        # Caption text
        caption_label = QLabel(self.prompt_text)
        caption_label.setWordWrap(True)
        caption_label.setAlignment(Qt.AlignCenter)
        caption_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #a6adc8; padding: 0 10px;")
        layout.addWidget(caption_label)

        # Action Buttons Layout
        btn_layout = QHBoxLayout()
        
        save_btn = QPushButton("Salvar Imagem")
        save_btn.clicked.connect(self.save_image)
        
        close_btn = QPushButton("Fechar")
        close_btn.setObjectName("btn_close")
        close_btn.clicked.connect(self.accept)
        
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

    def save_image(self):
        from PyQt5.QtWidgets import QFileDialog
        options = QFileDialog.Options()
        # Clean up prompt text to make a safe filename
        safe_prompt = "".join([c if c.isalnum() else "_" for c in self.prompt_text[:30]]).strip("_")
        default_name = f"dalle_mini_{safe_prompt}.png"
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Salvar Imagem", default_name, "PNG Files (*.png);;All Files (*)", options=options
        )
        if file_path:
            self.q_image.save(file_path, "PNG")


# ----------------- Main Window -----------------

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🖍️ DALL·E Mini - PyQt Generator")
        self.resize(900, 850)

        # Apply dark theme
        self.apply_dark_theme()

        # Initialize model variables
        self.model = None
        self.params = None
        self.vqgan = None
        self.vqgan_params = None
        self.processor = None

        self.setup_ui()
        self.update_load_button_state(self.model_combo.currentIndex())

    def apply_dark_theme(self):
        # Set stylesheet with premium colors (Catppuccin Mocha inspired)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #11111b;
            }
            QWidget {
                color: #cdd6f4;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QLineEdit {
                background-color: #1e1e2e;
                border: 2px solid #313244;
                border-radius: 8px;
                padding: 10px 15px;
                font-size: 14px;
                color: #cdd6f4;
            }
            QLineEdit:focus {
                border: 2px solid #89b4fa;
            }
            QPushButton {
                background-color: #89b4fa;
                color: #11111b;
                border-radius: 8px;
                padding: 10px 20px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #b4befe;
            }
            QPushButton:pressed {
                background-color: #74c7ec;
            }
            QPushButton:disabled {
                background-color: #45475a;
                color: #7f849c;
            }
            QProgressBar {
                background-color: #1e1e2e;
                border: 1px solid #313244;
                border-radius: 5px;
                text-align: center;
                color: #cdd6f4;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #a6e3a1;
                border-radius: 5px;
            }
            QScrollArea {
                border: none;
                background-color: #11111b;
            }
            QScrollBar:vertical {
                border: none;
                background: #1e1e2e;
                width: 10px;
                margin: 0px;
            }
            QScrollBar::handle:vertical {
                background: #45475a;
                min-height: 20px;
                border-radius: 5px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QStatusBar {
                background-color: #1e1e2e;
                color: #a6adc8;
            }
            QComboBox {
                background-color: #1e1e2e;
                border: 2px solid #313244;
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 13px;
                color: #cdd6f4;
            }
            QComboBox::drop-down {
                border: none;
                width: 30px;
            }
            QComboBox::down-arrow {
                image: none;
                border: 5px solid transparent;
                border-top-color: #cdd6f4;
                margin-top: 5px;
            }
            QComboBox QAbstractItemView {
                background-color: #1e1e2e;
                border: 2px solid #313244;
                selection-background-color: #45475a;
                selection-color: #89b4fa;
                color: #cdd6f4;
            }
        """)

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)

        # --- Header ---
        header_layout = QHBoxLayout()
        logo_label = QLabel("🖍️")
        logo_label.setStyleSheet("font-size: 32px;")
        title_layout = QVBoxLayout()
        title_label = QLabel("DALL·E Mini")
        title_label.setStyleSheet("font-size: 24px; font-weight: bold; color: #89b4fa;")
        subtitle_label = QLabel("Gerador de imagens local a partir de prompt de texto")
        subtitle_label.setStyleSheet("font-size: 12px; color: #a6adc8;")
        title_layout.addWidget(title_label)
        title_layout.addWidget(subtitle_label)
        
        header_layout.addWidget(logo_label)
        header_layout.addLayout(title_layout)
        header_layout.addStretch()
        main_layout.addLayout(header_layout)

        # --- Settings Row ---
        settings_layout = QHBoxLayout()
        model_label = QLabel("Versão do Modelo:")
        model_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #a6adc8; margin-right: 5px;")
        
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "DALL-E Mini (Leve, Rápido, ~1.7 GB)",
            "DALL-E Mega (Mais Detalhado, Pesado, ~5.2 GB)"
        ])
        self.model_combo.currentIndexChanged.connect(self.update_load_button_state)
        self.model_combo.setEnabled(True)
        
        self.load_model_btn = QPushButton("Carregar Modelo")
        self.load_model_btn.setStyleSheet("""
            QPushButton {
                background-color: #a6e3a1;
                color: #11111b;
                font-weight: bold;
                border-radius: 8px;
                padding: 6px 15px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #94e2d5;
            }
            QPushButton:disabled {
                background-color: #313244;
                color: #7f849c;
            }
        """)
        self.load_model_btn.clicked.connect(self.load_selected_model)
        
        settings_layout.addWidget(model_label)
        settings_layout.addWidget(self.model_combo, 1)
        settings_layout.addWidget(self.load_model_btn)
        settings_layout.addStretch(1)
        main_layout.addLayout(settings_layout)

        # --- Prompt Bar ---
        input_layout = QHBoxLayout()
        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText("Escreva um prompt para gerar imagens (ex: 'an astronaut riding a horse in space')...")
        self.prompt_input.setEnabled(False)  # Disabled until models load
        self.prompt_input.returnPressed.connect(self.start_generation)

        self.generate_btn = QPushButton("Gerar")
        self.generate_btn.setEnabled(False)
        self.generate_btn.clicked.connect(self.start_generation)

        self.stop_btn = QPushButton("Parar")
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #f38ba8;
                color: #11111b;
            }
            QPushButton:hover {
                background-color: #eba0ac;
            }
        """)
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self.stop_generation)

        input_layout.addWidget(self.prompt_input, 4)
        input_layout.addWidget(self.generate_btn, 1)
        input_layout.addWidget(self.stop_btn, 1)
        main_layout.addLayout(input_layout)

        # --- Progress Bar ---
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Aguardando carregamento de modelo. Selecione a versão e clique em 'Carregar Modelo'.")
        self.status_label.setStyleSheet("font-size: 13px; font-style: italic; color: #f9e2af;")
        main_layout.addWidget(self.status_label)

        # --- Image Grid Area ---
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        
        grid_widget = QWidget()
        grid_widget.setStyleSheet("background-color: #11111b;")
        self.grid_layout = QGridLayout(grid_widget)
        self.grid_layout.setSpacing(10)
        self.grid_layout.setContentsMargins(5, 5, 5, 5)

        # Create 2x2 image cards
        self.cards = []
        for i in range(4):
            card = ImageCard(i)
            card.clicked.connect(self.show_image_preview)
            row = i // 2
            col = i % 2
            self.grid_layout.addWidget(card, row, col)
            self.cards.append(card)

        scroll_area.setWidget(grid_widget)
        main_layout.addWidget(scroll_area, 1)

        # --- Status Bar ---
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Selecione um modelo e clique em Carregar Modelo.")

    # --- Model Loading Logic ---

    def update_load_button_state(self, index):
        model_id = "dalle-mini/dalle-mini" if index == 0 else "dalle-mini/dalle-mega"
        if hasattr(self, 'model_assets') and self.model_assets is not None and self.model_assets.get("model_id") == model_id:
            self.load_model_btn.setText("Modelo Carregado")
            self.load_model_btn.setEnabled(False)
        else:
            self.load_model_btn.setText("Carregar Modelo")
            self.load_model_btn.setEnabled(True)

    def load_selected_model(self):
        index = self.model_combo.currentIndex()
        model_id = "dalle-mini/dalle-mini" if index == 0 else "dalle-mini/dalle-mega"
        
        self.status_label.setText(f"Iniciando carregamento do {model_id}...")
        self.status_label.setStyleSheet("font-size: 13px; color: #f9e2af;")
        self.status_bar.showMessage(f"Carregando {model_id}...")
        
        # Disable inputs during loading
        self.prompt_input.setEnabled(False)
        self.generate_btn.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.load_model_btn.setEnabled(False)
        self.load_model_btn.setText("Carregando...")
        
        # Start model loading worker thread
        self.loader_thread = ModelLoaderWorker(model_id)
        self.loader_thread.status.connect(self.update_loading_status)
        self.loader_thread.failed.connect(self.handle_loading_failure)
        self.loader_thread.finished.connect(self.handle_loading_success)
        self.loader_thread.start()

    def update_loading_status(self, text):
        self.status_label.setText(text)
        self.status_bar.showMessage(text)

    def handle_loading_failure(self, error_msg):
        self.status_label.setText(f"Falha ao carregar modelo: {error_msg}")
        self.status_label.setStyleSheet("font-size: 13px; color: #f38ba8; font-weight: bold;")
        self.status_bar.showMessage("Erro ao carregar modelo.")
        self.model_combo.setEnabled(True)
        self.load_model_btn.setEnabled(True)
        self.load_model_btn.setText("Carregar Modelo")

    def handle_loading_success(self, model_assets):
        self.model_assets = model_assets

        # Update combobox selection to match loaded model
        model_id = model_assets.get("model_id", "dalle-mini/dalle-mini")
        index = 0 if model_id == "dalle-mini/dalle-mini" else 1
        self.model_combo.setCurrentIndex(index)

        # Enable inputs
        self.prompt_input.setEnabled(True)
        self.generate_btn.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.load_model_btn.setEnabled(False)
        self.load_model_btn.setText("Modelo Carregado")
        self.status_label.setText(f"Modelo {model_id} pronto para gerar!")
        self.status_label.setStyleSheet("font-size: 13px; color: #a6e3a1;")
        self.status_bar.showMessage(f"Modelo {model_id} pronto.")

    # --- Generation Logic ---

    def start_generation(self):
        prompt = self.prompt_input.text().strip()
        if not prompt:
            return

        # Prepare UI
        self.prompt_input.setEnabled(False)
        self.generate_btn.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.stop_btn.setVisible(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # Clear previous grid images/show placeholders
        for card in self.cards:
            card.show_placeholder()

        # Start generation thread
        self.gen_thread = GenerationWorker(prompt, self.model_assets)
        self.gen_thread.image_generated.connect(self.handle_image_generated)
        self.gen_thread.progress.connect(self.handle_progress_updated)
        self.gen_thread.finished.connect(self.handle_generation_finished)
        self.gen_thread.stopped_signal.connect(self.handle_generation_stopped)
        self.gen_thread.start()

    def handle_image_generated(self, index, q_image):
        if index < len(self.cards):
            self.cards[index].set_image(q_image)

    def show_image_preview(self, q_image):
        prompt = self.prompt_input.text().strip()
        if not prompt:
            prompt = "Imagem Gerada pelo DALL·E Mini"
        dialog = ImagePreviewDialog(self, q_image, prompt)
        dialog.exec_()

    def handle_progress_updated(self, percentage, status_text):
        self.progress_bar.setValue(percentage)
        self.status_label.setText(status_text)
        self.status_bar.showMessage(status_text)

    def handle_generation_finished(self):
        self.reset_ui_after_generation()
        self.status_label.setText("Geração finalizada! Pronto para o próximo prompt.")
        self.status_label.setStyleSheet("font-size: 13px; color: #a6e3a1;")
        self.status_bar.showMessage("Pronto.")

    def stop_generation(self):
        self.status_label.setText("Cancelando geração...")
        self.status_bar.showMessage("Cancelando...")
        self.gen_thread.stop()

    def handle_generation_stopped(self):
        self.reset_ui_after_generation()
        self.status_label.setText("Geração cancelada pelo usuário.")
        self.status_label.setStyleSheet("font-size: 13px; color: #f9e2af;")
        self.status_bar.showMessage("Pronto.")

    def reset_ui_after_generation(self):
        self.prompt_input.setEnabled(True)
        self.generate_btn.setEnabled(True)
        self.model_combo.setEnabled(True)
        self.update_load_button_state(self.model_combo.currentIndex())
        self.stop_btn.setVisible(False)
        self.progress_bar.setVisible(False)


# ----------------- App Entry Point -----------------

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
