"""
Bot Telegram untuk Deteksi Penyakit Mata
Menggunakan Weighted Ensemble Model (6 arsitektur CNN)
"""

import os
import sys
import io
import json
import logging
import numpy as np
from pathlib import Path

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from dotenv import load_dotenv
from PIL import Image
import tensorflow as tf

# Suppress TensorFlow logging
tf.get_logger().setLevel('ERROR')

from telegram import Update, BotCommand
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# Setup logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Load environment
load_dotenv()
TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')

if not TOKEN:
    raise ValueError("❌ TELEGRAM_BOT_TOKEN tidak ditemukan di file .env!")

# Konfigurasi
MODEL_DIR = Path("model")
ENSEMBLE_CONFIG_PATH = MODEL_DIR / "best_ensemble_config.json"
IMG_SIZE = (224, 224)

# Kelas penyakit
CLASSES = [
    "Normal",
    "Diabetes Retinopathy", 
    "Glaucoma",
    "Cataract",
    "Age-related Macular Degeneration",
    "Hypertensive Retinopathy",
    "Pathological Myopia",
    "Other Diseases"
]

EMOJI = {
    "Normal": "✅",
    "Diabetes Retinopathy": "🩸",
    "Glaucoma": "🔵",
    "Cataract": "🌫️",
    "Age-related Macular Degeneration": "👴",
    "Hypertensive Retinopathy": "💉",
    "Pathological Myopia": "👓",
    "Other Diseases": "🔍"
}

DESC = {
    "Normal": "Fundus mata dalam kondisi normal. Tidak ditemukan kelainan.",
    "Diabetes Retinopathy": "Retinopati Diabetik - kerusakan pembuluh darah retina akibat diabetes. Segera konsultasi ke dokter mata.",
    "Glaucoma": "Glaukoma - kerusakan saraf optik yang dapat menyebabkan kebutaan. Perlu penanganan segera.",
    "Cataract": "Katarak - kekeruhan pada lensa mata. Dapat ditangani dengan operasi.",
    "Age-related Macular Degeneration": "Degenerasi Makula - kerusakan pada bagian tengah retina. Konsultasi ke dokter mata.",
    "Hypertensive Retinopathy": "Retinopati Hipertensi - kerusakan pembuluh darah retina akibat tekanan darah tinggi.",
    "Pathological Myopia": "Miopia Patologis - rabun jauh parah dengan perubahan degeneratif. Perlu pemantauan rutin.",
    "Other Diseases": "Penyakit Mata Lainnya - terdeteksi kelainan yang tidak termasuk kategori utama. Konsultasi ke dokter mata."
}


def load_ensemble_config():
    """Load konfigurasi ensemble dari JSON"""
    if not ENSEMBLE_CONFIG_PATH.exists():
        raise FileNotFoundError(f"❌ File konfigurasi ensemble tidak ditemukan: {ENSEMBLE_CONFIG_PATH}")
    
    with open(ENSEMBLE_CONFIG_PATH, 'r') as f:
        config = json.load(f)
    
    return config


def load_ensemble_models(config):
    """Load semua model dalam ensemble"""
    weights = config['weights']
    model_paths = config['model_paths']
    
    print("\n" + "=" * 50)
    print("🔄 MEMUAT ENSEMBLE MODEL - HARAP TUNGGU")
    print(f"📦 Total model: {len(model_paths)}")
    print("⏳ Proses ini butuh beberapa menit...")
    print("📝 Output di bawah ini NORMAL - jangan khawatir!")
    print("=" * 50 + "\n")
    
    models = {}
    for i, (name, path) in enumerate(model_paths.items(), 1):
        full_path = MODEL_DIR / path
        if not full_path.exists():
            print(f"⚠️  [{i}/{len(model_paths)}] Model {name} tidak ditemukan: {full_path}, DILEWATI")
            continue
        
        print(f"🔄 [{i}/{len(model_paths)}] Memuat {name}... ", end="", flush=True)
        model = tf.keras.models.load_model(str(full_path), compile=False)
        models[name] = model
        print(f"✅ (bobot: {weights[name]:.2f})")
    
    if not models:
        raise RuntimeError("❌ Tidak ada model yang berhasil dimuat!")
    
    # Normalisasi bobot hanya untuk model yang berhasil dimuat
    loaded_weights = {k: weights[k] for k in models.keys()}
    total_w = sum(loaded_weights.values())
    normalized_weights = {k: v / total_w for k, v in loaded_weights.items()}
    
    print("\n" + "=" * 50)
    print(f"✅ ENSEMBLE BERHASIL DIMUAT! ({len(models)}/{len(model_paths)} model)")
    print("=" * 50 + "\n")
    
    return models, normalized_weights


def preprocess_image(image_bytes):
    """Preprocess gambar untuk model"""
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert('RGB')
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def ensemble_predict(img_array):
    """Prediksi menggunakan weighted ensemble"""
    weighted_preds = []
    
    for name, model in ensemble_models.items():
        raw_pred = model.predict(img_array, verbose=0)
        weighted_pred = raw_pred * ensemble_weights[name]
        weighted_preds.append(weighted_pred)
    
    # Jumlahkan prediksi berbobot
    final_probs = np.sum(weighted_preds, axis=0)
    
    return final_probs


def format_result(predictions):
    """Format hasil prediksi"""
    probs = predictions[0]
    top_idx = np.argmax(probs)
    top_class = CLASSES[top_idx]
    top_prob = probs[top_idx] * 100
    
    msg = "━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "🔬 <b>HASIL DETEKSI</b>\n"
    msg += "━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
    
    msg += f"{EMOJI[top_class]} <b>{top_class}</b>\n"
    msg += f"📊 Confidence: <b>{top_prob:.1f}%</b>\n\n"
    
    # Progress bar
    filled = int(top_prob / 5)
    bar = "█" * filled + "░" * (20 - filled)
    msg += f"[{bar}]\n\n"
    
    msg += f"📝 {DESC[top_class]}\n\n"
    
    # Top 3
    msg += "📈 <b>Top 3 Prediksi:</b>\n"
    top3 = np.argsort(probs)[::-1][:3]
    for i, idx in enumerate(top3, 1):
        name = CLASSES[idx]
        prob = probs[idx] * 100
        marker = " ◄" if idx == top_idx else ""
        msg += f"{i}. {EMOJI[name]} {name}: {prob:.1f}%{marker}\n"
    
    msg += "\n━━━━━━━━━━━━━━━━━━━━━━━━\n"
    msg += "⚕️ <i>Hasil ini hanya referensi. Konsultasi ke dokter untuk diagnosis profesional.</i>"
    
    return msg


# Command handlers
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler /start"""
    msg = (
        "👁️ <b>Bot Deteksi Penyakit Mata</b>\n\n"
        "Saya dapat mendeteksi 8 jenis kondisi mata dari foto fundus:\n\n"
        "✅ Normal\n"
        "🩸 Diabetes Retinopathy\n"
        "🔵 Glaucoma\n"
        "🌫️ Cataract\n"
        "👴 AMD\n"
        "💉 Hypertensive Retinopathy\n"
        "👓 Pathological Myopia\n"
        "🔍 Other Diseases\n\n"
        "📸 <b>Cara pakai:</b> Kirim foto fundus mata Anda!\n\n"
        "/help - Panduan lengkap\n"
        "/info - Info model"
    )
    await update.message.reply_text(msg, parse_mode='HTML')


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler /help"""
    msg = (
        "📖 <b>PANDUAN PENGGUNAAN</b>\n\n"
        "1️⃣ Kirim foto fundus mata (retina) ke bot\n"
        "2️⃣ Tunggu beberapa detik untuk analisis\n"
        "3️⃣ Terima hasil deteksi lengkap\n\n"
        "💡 <b>Tips:</b>\n"
        "• Gunakan foto fundus mata (bukan selfie)\n"
        "• Pastikan gambar jelas\n"
        "• Kirim sebagai foto atau file gambar\n\n"
        "⚠️ <i>Bot ini bukan pengganti dokter profesional</i>"
    )
    await update.message.reply_text(msg, parse_mode='HTML')


async def info_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler /info"""
    # Buat daftar model & bobot
    model_list = "\n".join(
        f"  • {name}: {weight:.0%}"
        for name, weight in ensemble_weights.items()
    )
    
    metrics = ensemble_config.get('metrics', {})
    acc = metrics.get('accuracy', 0) * 100
    f1 = metrics.get('f1_score', 0) * 100
    auc = metrics.get('auc_roc', 0) * 100
    
    msg = (
        "🧠 <b>INFORMASI MODEL</b>\n\n"
        f"📊 Arsitektur: <b>Weighted Ensemble ({len(ensemble_models)} model)</b>\n"
        "📁 Dataset: <b>ODIR-5K</b>\n"
        "🏷️ Jumlah Kelas: <b>8</b>\n"
        "📐 Input Size: <b>224×224</b>\n\n"
        "🏗️ <b>Model dalam Ensemble:</b>\n"
        f"{model_list}\n\n"
        "📈 <b>Performa Ensemble:</b>\n"
        f"  • Accuracy: <b>{acc:.1f}%</b>\n"
        f"  • F1 Score: <b>{f1:.1f}%</b>\n"
        f"  • AUC-ROC: <b>{auc:.1f}%</b>\n\n"
        "Weighted Ensemble menggabungkan prediksi dari beberapa "
        "arsitektur CNN dengan bobot optimal, menghasilkan "
        "prediksi yang lebih akurat dan robust dibanding model tunggal.\n\n"
        "Dataset ODIR-5K berisi ribuan foto fundus mata dengan "
        "berbagai kondisi penyakit mata."
    )
    await update.message.reply_text(msg, parse_mode='HTML')


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler untuk foto"""
    msg = await update.message.reply_text(
        "🔄 <b>Memproses gambar...</b>\n"
        f"⏳ Menganalisis dengan {len(ensemble_models)} model ensemble...",
        parse_mode='HTML'
    )
    
    try:
        # Download foto
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)
        
        buffer = io.BytesIO()
        await file.download_to_memory(buffer)
        image_bytes = buffer.getvalue()
        
        logger.info(f"Foto diterima: {len(image_bytes)} bytes dari user {update.effective_user.id}")
        
        # Preprocess dan prediksi ensemble
        img_array = preprocess_image(image_bytes)
        predictions = ensemble_predict(img_array)
        
        # Format hasil
        result = format_result(predictions)
        await msg.edit_text(result, parse_mode='HTML')
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        await msg.edit_text(
            "❌ <b>Terjadi kesalahan</b>\n\n"
            "Pastikan Anda mengirim foto fundus mata yang valid.\n"
            "Silakan coba lagi.",
            parse_mode='HTML'
        )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler untuk file/dokumen"""
    doc = update.message.document
    
    if doc.mime_type and doc.mime_type.startswith('image/'):
        msg = await update.message.reply_text(
            "🔄 <b>Memproses gambar...</b>\n"
            f"⏳ Menganalisis dengan {len(ensemble_models)} model ensemble...",
            parse_mode='HTML'
        )
        
        try:
            file = await context.bot.get_file(doc.file_id)
            buffer = io.BytesIO()
            await file.download_to_memory(buffer)
            image_bytes = buffer.getvalue()
            
            logger.info(f"File diterima: {doc.file_name} dari user {update.effective_user.id}")
            
            img_array = preprocess_image(image_bytes)
            predictions = ensemble_predict(img_array)
            
            result = format_result(predictions)
            await msg.edit_text(result, parse_mode='HTML')
            
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)
            await msg.edit_text(
                "❌ <b>Terjadi kesalahan</b>\n\n"
                "Pastikan file adalah gambar yang valid.\n"
                "Silakan coba lagi.",
                parse_mode='HTML'
            )
    else:
        await update.message.reply_text(
            "📸 Silakan kirim <b>foto fundus mata</b> (format gambar).\n"
            "File yang Anda kirim bukan gambar.",
            parse_mode='HTML'
        )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handler untuk teks biasa"""
    await update.message.reply_text(
        "📸 Silakan kirim <b>foto fundus mata</b> untuk dianalisis.\n\n"
        "Gunakan /help untuk panduan.",
        parse_mode='HTML'
    )


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    """Global error handler"""
    logger.error(f"Exception: {context.error}", exc_info=context.error)


async def post_init(app: Application):
    """Setup bot commands"""
    commands = [
        BotCommand("start", "🚀 Mulai bot"),
        BotCommand("help", "📖 Panduan"),
        BotCommand("info", "🧠 Info model")
    ]
    await app.bot.set_my_commands(commands)


def main():
    """Main function"""
    print("=" * 50)
    print("🔬 Bot Deteksi Penyakit Mata")
    print("   Model: Weighted Ensemble | Dataset: ODIR-5K")
    print("=" * 50)
    print()
    
    # Load ensemble config & models
    global ensemble_config, ensemble_models, ensemble_weights
    ensemble_config = load_ensemble_config()
    ensemble_models, ensemble_weights = load_ensemble_models(ensemble_config)
    print()
    
    # Build aplikasi
    app = Application.builder().token(TOKEN).post_init(post_init).build()
    
    # Register handlers
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("info", info_command))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(error_handler)
    
    # Run bot
    print("🚀 Bot sedang berjalan...")
    print("📱 Buka Telegram dan cari bot Anda!")
    print("⏹️  Tekan Ctrl+C untuk berhenti\n")
    
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
