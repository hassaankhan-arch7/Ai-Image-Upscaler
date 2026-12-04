import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
import requests
import time
import io

# --- 1. Model Architecture Definitions ---
class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super(ResidualDenseBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x

class RRDB(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x

class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super(RRDBNet, self).__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out

# --- 2. Caching & Weight Acquisition ---
@st.cache_resource
def get_system_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_super_resolution_model(weights_path):
    device = get_system_device()
    model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
    state_dict = torch.load(weights_path, map_location=device)
    if "params_ema" in state_dict:
        state_dict = state_dict["params_ema"]
    elif "params" in state_dict:
        state_dict = state_dict["params"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device)
    return model

def download_model_weights(url, dest_path):
    if os.path.exists(dest_path):
        return
    with st.spinner("Downloading pre-trained GAN Weights (67MB)... Please wait."):
        response = requests.get(url, stream=True)
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024*1024):
                if chunk:
                    f.write(chunk)

# --- 3. Tiled Inference Engine Implementation ---
class StreamlitInferenceEngine:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def process_image(self, pil_image, scale=4, tile_size=256, tile_pad=10):
        img_np = np.array(pil_image).astype(np.float32) / 255.0
        if len(img_np.shape) == 2:
            img_np = np.stack([img_np, img_np, img_np], axis=-1)
        elif img_np.shape[2] == 4:
            img_np = img_np[:, :, :3]

        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(self.device)
        _, C, H, W = img_tensor.shape
        scale_factor = self.model.scale
        output_h, output_w = H * scale_factor, W * scale_factor
        output_tensor = torch.zeros((1, C, output_h, output_w), device=self.device)

        stride = tile_size - 2 * tile_pad
        h_idx_list = list(range(0, H - tile_size, stride)) + [max(0, H - tile_size)]
        w_idx_list = list(range(0, W - tile_size, stride)) + [max(0, W - tile_size)]

        if H <= tile_size and W <= tile_size:
            output_tensor = self.model(img_tensor)
        else:
            for h_start in h_idx_list:
                for w_start in w_idx_list:
                    h_end = min(h_start + tile_size, H)
                    w_end = min(w_start + tile_size, W)
                    tile = img_tensor[:, :, h_start:h_end, w_start:w_end]
                    tile_out = self.model(tile)
                    out_h_start = h_start * scale_factor
                    out_h_end = h_end * scale_factor
                    out_w_start = w_start * scale_factor
                    out_w_end = w_end * scale_factor
                    output_tensor[:, :, out_h_start:out_h_end, out_w_start:out_w_end] = tile_out

        output_np = output_tensor.squeeze().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        output_img = Image.fromarray((output_np * 255.0).astype(np.uint8))
        if scale != scale_factor:
            new_w = int(pil_image.width * scale)
            new_h = int(pil_image.height * scale)
            output_img = output_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return output_img

    def upscale_to_target(self, pil_image, target_type="4x", custom_dims=None, tile_size=256):
        w, h = pil_image.size
        if target_type == "2x":
            return self.process_image(pil_image, scale=2, tile_size=tile_size)
        elif target_type == "4x":
            return self.process_image(pil_image, scale=4, tile_size=tile_size)
        elif target_type in ["2K", "4K", "Custom"]:
            if target_type == "2K":
                max_dim = 2560
            elif target_type == "4K":
                max_dim = 3840
            else:
                max_dim = max(custom_dims) if custom_dims else 1920

            if w >= h:
                target_w = max_dim
                target_h = int(h * (max_dim / w))
            else:
                target_h = max_dim
                target_w = int(w * (max_dim / h))
            sr_img = self.process_image(pil_image, scale=4, tile_size=tile_size)
            return sr_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return pil_image

# --- 4. User Interface App Layout ---
st.set_page_config(page_title="AI Image Super-Resolution Dashboard", layout="wide", initial_sidebar_state="expanded")

# Color Styling applied directly to elements
st.markdown("""<div style='text-align: center; margin-bottom: 20px;'>
<h1 style='color: #FF4B4B; font-family: sans-serif;'>AI Image Super-Resolution Engine</h1>
<p style='color: #7f8c8d;'>A University Project: Enhancing Images to HD, 2K, and 4K Resolutions using a Pure PyTorch Real-ESRGAN Model</p>
</div>""", unsafe_allow_html=True)

# Model weights preparation
weights_dir = "weights"
os.makedirs(weights_dir, exist_ok=True)
weights_path = os.path.join(weights_dir, "RealESRGAN_x4plus.pth")
weights_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"

try:
    download_model_weights(weights_url, weights_path)
    device = get_system_device()
    model_net = load_super_resolution_model(weights_path)
    inference_engine = StreamlitInferenceEngine(model_net, device)
    system_status = f"✅ Model successfully initialized. Running on: **{device.type.upper()}**"
except Exception as error_msg:
    system_status = f"❌ Model initialization error: {str(error_msg)}"

# Sidebar Control Panel
with st.sidebar:
    st.header("⚙️ Options Panel")
    st.markdown(system_status)

    scale_option = st.selectbox("Upscaling Mode", ["2x", "4x", "2K", "4K", "Custom"])

    custom_width, custom_height = None, None
    if scale_option == "Custom":
        custom_width = st.number_input("Target Width", min_value=128, max_value=8192, value=1920)
        custom_height = st.number_input("Target Height", min_value=128, max_value=8192, value=1080)

    st.subheader("🧠 Hardware Optimization")
    tile_size_sel = st.slider("Tile Size", min_value=128, max_value=512, value=256, step=128,
                              help="Smaller tile size handles higher resolutions on low-memory servers.")

    export_format = st.radio("Save Format", ["PNG", "JPEG"])
    jpeg_quality = 95
    if export_format == "JPEG":
        jpeg_quality = st.slider("Compression Quality", 10, 100, 95)

# Main Page Image Interface
uploaded_file = st.file_uploader("Choose an Image File (PNG, JPG, JPEG, WEBP)", type=["png", "jpg", "jpeg", "webp"])

if uploaded_file is not None:
    img_bytes = uploaded_file.read()
    input_image = Image.open(io.BytesIO(img_bytes))
    orig_w, orig_h = input_image.size

    st.info(f"Original Resolution: {orig_w}x{orig_h} | Base Size: {len(img_bytes)/1024:.1f} KB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(input_image, use_container_width=True)

    with col2:
        st.subheader("Enhanced Output (Preview)")
        placeholder = st.empty()
        placeholder.text("Waiting for user interaction... Adjust your settings in the sidebar panel and click the Enhance button.")

    if st.button("⚡ Enhance Image", type="primary"):
        with st.spinner("AI Model Processing... Performing tiled mathematical reconstruction."):
            time_start = time.time()
            target_dims = (custom_width, custom_height) if scale_option == "Custom" else None

            try:
                output_image = inference_engine.upscale_to_target(
                    input_image,
                    target_type=scale_option,
                    custom_dims=target_dims,
                    tile_size=tile_size_sel
                )
                elapsed_sec = time.time() - time_start

                with col2:
                    placeholder.image(output_image, use_container_width=True)

                out_bytes = io.BytesIO()
                out_mime = "image/png" if export_format == "PNG" else "image/jpeg"
                out_ext = ".png" if export_format == "PNG" else ".jpg"

                if export_format == "PNG":
                    output_image.save(out_bytes, format="PNG")
                else:
                    output_image.convert("RGB").save(out_bytes, format="JPEG", quality=jpeg_quality)

                st.success(f"✨ Enhanced successfully in {elapsed_sec:.2f} seconds! Final Resolution: {output_image.width}x{output_image.height}")

                st.download_button(
                    label="⬇️ Download Enhanced Image",
                    data=out_bytes.getvalue(),
                    file_name=f"enhanced_{uploaded_file.name.rsplit('.', 1)[0]}{out_ext}",
                    mime=out_mime,
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"An error occurred during super-resolution processing: {str(e)}")
                st.warning("💡 Try lowering the 'Tile Size' slider on the side panel to resolve resource limits.")
