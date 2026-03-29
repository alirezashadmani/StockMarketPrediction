#!/usr/bin/env python3
"""
Stock Market Prediction — Tkinter GUI Application

A fully functional GUI that integrates all stock market prediction models:
  - DeepCNN, ResNet50, VGG16, VGG19 (deep learning)
  - Random Forest, KNN (traditional ML)

Features:
  - Download stock data from Yahoo Finance
  - Preprocess: generate candlestick chart images and labels
  - Train any model with configurable hyperparameters
  - View evaluation metrics (Accuracy, Specificity, Sensitivity, MCC, F1)
  - Threaded training to keep the UI responsive
  - Full logging in a scrollable text widget
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
from datetime import datetime

# Ensure the package root is on sys.path for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

# ── Lazy imports (done at runtime so the GUI launches instantly) ─────────────
# We import heavy modules only when needed inside button callbacks.


class StockPredictionApp:
    """Main application window."""

    # ── Color palette ────────────────────────────────────────────────────────
    BG_DARK = "#1a1a2e"
    BG_MEDIUM = "#16213e"
    BG_LIGHT = "#0f3460"
    ACCENT = "#e94560"
    ACCENT_HOVER = "#ff6b6b"
    TEXT_LIGHT = "#f0f0f0"
    TEXT_DIM = "#a0a0b0"
    SUCCESS = "#4ecdc4"
    WARNING = "#f7b731"
    ENTRY_BG = "#222244"
    ENTRY_FG = "#f0f0f0"

    MODEL_MAP = {
        "DeepCNN": "deep_cnn",
        "ResNet50": "resnet50",
        "VGG16": "vgg16",
        "VGG19": "vgg19",
        "Random Forest": "random_forest",
        "KNN": "knn",
    }

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("📈 Stock Market Prediction")
        self.root.geometry("960x780")
        self.root.configure(bg=self.BG_DARK)
        self.root.minsize(900, 700)

        # Track running threads
        self._running = False

        self._setup_styles()
        self._build_ui()
        self._log("Application started. Configure parameters and click an action.")

    # ── Styles ───────────────────────────────────────────────────────────────

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("Dark.TFrame", background=self.BG_DARK)
        style.configure("Card.TFrame", background=self.BG_MEDIUM)
        style.configure(
            "Dark.TLabel",
            background=self.BG_DARK,
            foreground=self.TEXT_LIGHT,
            font=("Helvetica", 11),
        )
        style.configure(
            "Card.TLabel",
            background=self.BG_MEDIUM,
            foreground=self.TEXT_LIGHT,
            font=("Helvetica", 11),
        )
        style.configure(
            "Header.TLabel",
            background=self.BG_DARK,
            foreground=self.ACCENT,
            font=("Helvetica", 20, "bold"),
        )
        style.configure(
            "SubHeader.TLabel",
            background=self.BG_MEDIUM,
            foreground=self.SUCCESS,
            font=("Helvetica", 13, "bold"),
        )
        style.configure(
            "Accent.TButton",
            background=self.ACCENT,
            foreground="white",
            font=("Helvetica", 11, "bold"),
            padding=(12, 6),
        )
        style.map(
            "Accent.TButton",
            background=[("active", self.ACCENT_HOVER)],
        )
        style.configure(
            "Success.TButton",
            background=self.SUCCESS,
            foreground=self.BG_DARK,
            font=("Helvetica", 11, "bold"),
            padding=(12, 6),
        )
        style.map(
            "Success.TButton",
            background=[("active", "#6ee7de")],
        )
        style.configure(
            "Dark.TLabelframe",
            background=self.BG_MEDIUM,
            foreground=self.SUCCESS,
            font=("Helvetica", 11, "bold"),
        )
        style.configure(
            "Dark.TLabelframe.Label",
            background=self.BG_MEDIUM,
            foreground=self.SUCCESS,
            font=("Helvetica", 11, "bold"),
        )
        style.configure(
            "TCombobox",
            fieldbackground=self.ENTRY_BG,
            background=self.BG_LIGHT,
            foreground=self.ENTRY_FG,
            selectbackground=self.ACCENT,
            font=("Helvetica", 11),
        )
        style.configure(
            "TSpinbox",
            fieldbackground=self.ENTRY_BG,
            background=self.BG_LIGHT,
            foreground=self.ENTRY_FG,
            font=("Helvetica", 11),
        )
        style.configure(
            "TEntry",
            fieldbackground=self.ENTRY_BG,
            foreground=self.ENTRY_FG,
            font=("Helvetica", 11),
        )

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        # Main container
        main = ttk.Frame(self.root, style="Dark.TFrame")
        main.pack(fill=tk.BOTH, expand=True, padx=16, pady=12)

        # Header
        ttk.Label(
            main, text="📈 Stock Market Prediction", style="Header.TLabel"
        ).pack(anchor="w", pady=(0, 8))
        ttk.Label(
            main,
            text="Train CNN & ML models on candlestick chart data",
            style="Dark.TLabel",
        ).pack(anchor="w", pady=(0, 12))

        # ── Top row: two cards side-by-side ──────────────────────────────────
        top_row = ttk.Frame(main, style="Dark.TFrame")
        top_row.pack(fill=tk.X, pady=(0, 10))
        top_row.columnconfigure(0, weight=1)
        top_row.columnconfigure(1, weight=1)

        self._build_data_card(top_row)
        self._build_model_card(top_row)

        # ── Action buttons ───────────────────────────────────────────────────
        btn_frame = ttk.Frame(main, style="Dark.TFrame")
        btn_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Button(
            btn_frame, text="⬇  Download Data", style="Accent.TButton",
            command=self._on_download,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            btn_frame, text="🔧  Preprocess", style="Accent.TButton",
            command=self._on_preprocess,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            btn_frame, text="🚀  Train Model", style="Success.TButton",
            command=self._on_train,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            btn_frame, text="📂  Browse Dataset", style="Accent.TButton",
            command=self._on_browse_dataset,
        ).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            btn_frame, text="🗑  Clear Log", style="Accent.TButton",
            command=self._clear_log,
        ).pack(side=tk.RIGHT)

        # ── Log output ──────────────────────────────────────────────────────
        log_label = ttk.Label(main, text="Log Output", style="Dark.TLabel")
        log_label.pack(anchor="w", pady=(4, 2))

        self.log_text = scrolledtext.ScrolledText(
            main,
            wrap=tk.WORD,
            height=16,
            bg=self.BG_MEDIUM,
            fg=self.TEXT_LIGHT,
            insertbackground=self.TEXT_LIGHT,
            font=("Consolas", 10),
            relief=tk.FLAT,
            borderwidth=0,
            padx=10,
            pady=8,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.configure(state=tk.DISABLED)

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = tk.Label(
            main,
            textvariable=self.status_var,
            bg=self.BG_DARK,
            fg=self.TEXT_DIM,
            font=("Helvetica", 9),
            anchor="w",
        )
        status_bar.pack(fill=tk.X, pady=(6, 0))

    def _build_data_card(self, parent):
        """Build the Data Configuration card."""
        card = ttk.LabelFrame(
            parent, text="  Data Configuration  ", style="Dark.TLabelframe"
        )
        card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        inner = ttk.Frame(card, style="Card.TFrame")
        inner.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        row = 0
        # Ticker
        ttk.Label(inner, text="Ticker Symbol:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.ticker_var = tk.StringVar(value="AAPL")
        ttk.Entry(inner, textvariable=self.ticker_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        row += 1
        # Training start date
        ttk.Label(inner, text="Train Start:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.train_start_var = tk.StringVar(value="2000-01-01")
        ttk.Entry(inner, textvariable=self.train_start_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        row += 1
        # Training end date
        ttk.Label(inner, text="Train End:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.train_end_var = tk.StringVar(value="2016-12-31")
        ttk.Entry(inner, textvariable=self.train_end_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        row += 1
        # Testing start date
        ttk.Label(inner, text="Test Start:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.test_start_var = tk.StringVar(value="2017-01-01")
        ttk.Entry(inner, textvariable=self.test_start_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        row += 1
        # Testing end date
        ttk.Label(inner, text="Test End:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.test_end_var = tk.StringVar(value="2024-12-31")
        ttk.Entry(inner, textvariable=self.test_end_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        row += 1
        # Sequence length
        ttk.Label(inner, text="Window Length:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.seq_len_var = tk.IntVar(value=20)
        ttk.Spinbox(
            inner, from_=5, to=100, textvariable=self.seq_len_var, width=16
        ).grid(row=row, column=1, sticky="ew", pady=3, padx=(6, 0))

        row += 1
        # Volume checkbox
        self.use_volume_var = tk.BooleanVar(value=False)
        vol_cb = tk.Checkbutton(
            inner,
            text="Include Volume Overlay",
            variable=self.use_volume_var,
            bg=self.BG_MEDIUM,
            fg=self.TEXT_LIGHT,
            selectcolor=self.BG_DARK,
            activebackground=self.BG_MEDIUM,
            activeforeground=self.TEXT_LIGHT,
            font=("Helvetica", 10),
        )
        vol_cb.grid(row=row, column=0, columnspan=2, sticky="w", pady=3)

        inner.columnconfigure(1, weight=1)

    def _build_model_card(self, parent):
        """Build the Model Configuration card."""
        card = ttk.LabelFrame(
            parent, text="  Model Configuration  ", style="Dark.TLabelframe"
        )
        card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        inner = ttk.Frame(card, style="Card.TFrame")
        inner.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        row = 0
        # Model selection
        ttk.Label(inner, text="Model:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.model_var = tk.StringVar(value="DeepCNN")
        model_combo = ttk.Combobox(
            inner,
            textvariable=self.model_var,
            values=list(self.MODEL_MAP.keys()),
            state="readonly",
            width=16,
        )
        model_combo.grid(row=row, column=1, sticky="ew", pady=3, padx=(6, 0))

        row += 1
        # Image dimension
        ttk.Label(inner, text="Image Dimension:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.dim_var = tk.IntVar(value=50)
        ttk.Spinbox(
            inner, from_=20, to=224, textvariable=self.dim_var, width=16
        ).grid(row=row, column=1, sticky="ew", pady=3, padx=(6, 0))

        row += 1
        # Epochs
        ttk.Label(inner, text="Epochs:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.epochs_var = tk.IntVar(value=10)
        ttk.Spinbox(
            inner, from_=1, to=500, textvariable=self.epochs_var, width=16
        ).grid(row=row, column=1, sticky="ew", pady=3, padx=(6, 0))

        row += 1
        # Batch size
        ttk.Label(inner, text="Batch Size:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.batch_var = tk.IntVar(value=8)
        ttk.Spinbox(
            inner, from_=1, to=512, textvariable=self.batch_var, width=16
        ).grid(row=row, column=1, sticky="ew", pady=3, padx=(6, 0))

        row += 1
        # Learning rate
        ttk.Label(inner, text="Learning Rate:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.lr_var = tk.StringVar(value="0.0001")
        ttk.Entry(inner, textvariable=self.lr_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        row += 1
        # Dataset directory
        ttk.Label(inner, text="Dataset Dir:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.dataset_dir_var = tk.StringVar(value="")
        ttk.Entry(inner, textvariable=self.dataset_dir_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        row += 1
        # Output file
        ttk.Label(inner, text="Results File:", style="Card.TLabel").grid(
            row=row, column=0, sticky="w", pady=3
        )
        self.output_var = tk.StringVar(value="results.txt")
        ttk.Entry(inner, textvariable=self.output_var, width=18).grid(
            row=row, column=1, sticky="ew", pady=3, padx=(6, 0)
        )

        inner.columnconfigure(1, weight=1)

    # ── Logging ──────────────────────────────────────────────────────────────

    def _log(self, msg: str, tag: str = ""):
        """Append a message to the log widget (thread-safe)."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        full_msg = f"[{timestamp}] {msg}\n"

        def _append():
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, full_msg)
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)

        self.root.after(0, _append)

    def _set_status(self, msg: str):
        self.root.after(0, lambda: self.status_var.set(msg))

    def _clear_log(self):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

    # ── Guard for concurrent execution ───────────────────────────────────────

    def _guard_running(self) -> bool:
        if self._running:
            messagebox.showwarning(
                "Busy", "A task is already running. Please wait."
            )
            return True
        return False

    # ── Download action ──────────────────────────────────────────────────────

    def _on_download(self):
        if self._guard_running():
            return

        ticker = self.ticker_var.get().strip()
        if not ticker:
            messagebox.showerror("Error", "Please enter a ticker symbol.")
            return

        self._running = True
        self._set_status(f"Downloading {ticker} data...")

        def worker():
            try:
                from utils.data_downloader import download_stock_data

                stockdatas_dir = os.path.join(SCRIPT_DIR, "stockdatas")
                os.makedirs(stockdatas_dir, exist_ok=True)

                # Download training data
                self._log(f"Downloading training data for {ticker}...")
                train_path = os.path.join(
                    stockdatas_dir, f"{ticker}_training.csv"
                )
                download_stock_data(
                    ticker=ticker,
                    start_date=self.train_start_var.get(),
                    end_date=self.train_end_var.get(),
                    output_path=train_path,
                    overwrite=True,
                )
                self._log(f"✓ Training data saved: {train_path}")

                # Download testing data
                self._log(f"Downloading testing data for {ticker}...")
                test_path = os.path.join(
                    stockdatas_dir, f"{ticker}_testing.csv"
                )
                download_stock_data(
                    ticker=ticker,
                    start_date=self.test_start_var.get(),
                    end_date=self.test_end_var.get(),
                    output_path=test_path,
                    overwrite=True,
                )
                self._log(f"✓ Testing data saved: {test_path}")
                self._set_status("Download complete.")

            except Exception as e:
                self._log(f"✗ Download error: {e}")
                self._set_status("Download failed.")
            finally:
                self._running = False

        threading.Thread(target=worker, daemon=True).start()

    # ── Preprocess action ────────────────────────────────────────────────────

    def _on_preprocess(self):
        if self._guard_running():
            return

        ticker = self.ticker_var.get().strip()
        if not ticker:
            messagebox.showerror("Error", "Please enter a ticker symbol.")
            return

        self._running = True
        self._set_status(f"Preprocessing {ticker}...")

        def worker():
            try:
                from preprocessing.candlestick import ohlc_to_candlestick
                from preprocessing.labeling import create_labels
                from preprocessing.dataset_generator import generate_dataset

                stockdatas_dir = os.path.join(SCRIPT_DIR, "stockdatas")
                dataset_base = os.path.join(SCRIPT_DIR, "dataset")
                seq_len = self.seq_len_var.get()
                dim = self.dim_var.get()
                use_vol = self.use_volume_var.get()

                # Step 1: Create labels
                for dtype in ["training", "testing"]:
                    csv_path = os.path.join(
                        stockdatas_dir, f"{ticker}_{dtype}.csv"
                    )
                    if not os.path.exists(csv_path):
                        self._log(f"✗ File not found: {csv_path}")
                        self._log("  Please download data first.")
                        self._running = False
                        return

                    self._log(f"Creating labels for {dtype}...")
                    label_path = os.path.join(
                        SCRIPT_DIR,
                        f"{ticker}_{dtype}_label_{seq_len}.txt",
                    )
                    create_labels(csv_path, seq_len, label_path)
                    self._log(f"✓ Labels saved: {label_path}")

                # Step 2: Generate candlestick images
                for dtype in ["training", "testing"]:
                    csv_path = os.path.join(
                        stockdatas_dir, f"{ticker}_{dtype}.csv"
                    )
                    self._log(f"Generating candlestick images for {dtype}...")
                    ohlc_to_candlestick(
                        csv_path=csv_path,
                        seq_len=seq_len,
                        dataset_type=dtype,
                        dimension=dim,
                        use_volume=use_vol,
                        output_base=dataset_base,
                        progress_callback=lambda cur, tot: self._log(
                            f"  Progress: {cur}/{tot} images"
                        ),
                    )

                # Step 3: Organize into train/test/0/1 structure
                self._log("Organizing dataset...")
                origin_subdir = os.path.join(
                    f"{seq_len}_{dim}", ticker
                )
                target_name = f"dataset_{ticker}_{seq_len}_{dim}"
                generate_dataset(
                    path_dir=dataset_base,
                    origin_dir=origin_subdir,
                    target_dir=target_name,
                )

                final_dataset_dir = os.path.join(
                    dataset_base, target_name
                )
                self.dataset_dir_var.set(final_dataset_dir)
                self._log(f"✓ Dataset ready: {final_dataset_dir}")
                self._set_status("Preprocessing complete.")

            except Exception as e:
                self._log(f"✗ Preprocessing error: {e}")
                import traceback
                self._log(traceback.format_exc())
                self._set_status("Preprocessing failed.")
            finally:
                self._running = False

        threading.Thread(target=worker, daemon=True).start()

    # ── Train action ─────────────────────────────────────────────────────────

    def _on_train(self):
        if self._guard_running():
            return

        dataset_dir = self.dataset_dir_var.get().strip()
        if not dataset_dir:
            messagebox.showerror(
                "Error",
                "Please specify a dataset directory.\n"
                "Run preprocessing first or browse to an existing dataset.",
            )
            return
        if not os.path.isdir(dataset_dir):
            messagebox.showerror(
                "Error",
                f"Dataset directory not found:\n{dataset_dir}",
            )
            return

        model_name = self.model_var.get()
        model_key = self.MODEL_MAP.get(model_name)
        if not model_key:
            messagebox.showerror("Error", "Please select a model.")
            return

        try:
            lr = float(self.lr_var.get())
        except ValueError:
            messagebox.showerror("Error", "Learning rate must be a number.")
            return

        self._running = True
        self._set_status(f"Training {model_name}...")

        def worker():
            try:
                dim = self.dim_var.get()
                epochs = self.epochs_var.get()
                batch_size = self.batch_var.get()
                output_file = self.output_var.get()

                # Change working directory so model files are saved in project
                os.chdir(SCRIPT_DIR)

                self._log(f"Starting {model_name} training...")
                self._log(f"  Dataset: {dataset_dir}")
                self._log(f"  Dimension: {dim}, Epochs: {epochs}, "
                          f"Batch: {batch_size}, LR: {lr}")

                if model_key == "deep_cnn":
                    from models.deep_cnn import train_deep_cnn
                    metrics = train_deep_cnn(
                        data_directory=dataset_dir,
                        dimension=dim, epochs=epochs,
                        batch_size=batch_size, output_file=output_file,
                        learning_rate=lr,
                        progress_callback=self._log,
                    )
                elif model_key == "resnet50":
                    from models.resnet50 import train_resnet50
                    metrics = train_resnet50(
                        data_directory=dataset_dir,
                        dimension=dim, epochs=epochs,
                        batch_size=batch_size, output_file=output_file,
                        learning_rate=lr,
                        progress_callback=self._log,
                    )
                elif model_key == "vgg16":
                    from models.vgg16 import train_vgg16
                    metrics = train_vgg16(
                        data_directory=dataset_dir,
                        dimension=dim, epochs=epochs,
                        batch_size=batch_size, output_file=output_file,
                        learning_rate=lr,
                        progress_callback=self._log,
                    )
                elif model_key == "vgg19":
                    from models.vgg19 import train_vgg19
                    metrics = train_vgg19(
                        data_directory=dataset_dir,
                        dimension=dim, epochs=epochs,
                        batch_size=batch_size, output_file=output_file,
                        learning_rate=lr,
                        progress_callback=self._log,
                    )
                elif model_key == "random_forest":
                    from models.random_forest import train_random_forest
                    metrics = train_random_forest(
                        data_directory=dataset_dir,
                        dimension=dim, output_file=output_file,
                        progress_callback=self._log,
                    )
                elif model_key == "knn":
                    from models.knn import train_knn
                    metrics = train_knn(
                        data_directory=dataset_dir,
                        dimension=dim, output_file=output_file,
                        progress_callback=self._log,
                    )

                self._log("═" * 50)
                self._log(f"  ✓ {model_name} — RESULTS")
                self._log(f"  Accuracy:    {metrics.accuracy}")
                self._log(f"  Specificity: {metrics.specificity}")
                self._log(f"  Sensitivity: {metrics.sensitivity}")
                self._log(f"  MCC:         {metrics.mcc}")
                self._log("═" * 50)
                self._set_status(
                    f"{model_name} complete — Accuracy: {metrics.accuracy}"
                )

            except Exception as e:
                self._log(f"✗ Training error: {e}")
                import traceback
                self._log(traceback.format_exc())
                self._set_status("Training failed.")
            finally:
                self._running = False

        threading.Thread(target=worker, daemon=True).start()

    # ── Browse action ────────────────────────────────────────────────────────

    def _on_browse_dataset(self):
        dir_path = filedialog.askdirectory(
            title="Select Dataset Directory",
            initialdir=os.path.join(SCRIPT_DIR, "dataset"),
        )
        if dir_path:
            self.dataset_dir_var.set(dir_path)
            self._log(f"Dataset directory set to: {dir_path}")


def main():
    root = tk.Tk()
    app = StockPredictionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
