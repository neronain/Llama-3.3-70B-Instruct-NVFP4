Deploying Llama-3.3-70B-Instruct-NVFP4 on NVIDIA DGX Spark (128GB)

คู่มือฉบับนี้จัดทำขึ้นเพื่อเป็นแนวทางการติดตั้งและ Deploy โมเดล **Llama-3.3-70B-Instruct-NVFP4** บนฮาร์ดแวร์ **NVIDIA DGX Spark (128GB)** อย่างถูกต้องและมีประสิทธิภาพสูงที่สุด โดยใช้ **vLLM** เป็น Inference Engine

---

## 📊 1. การวิเคราะห์สถาปัตยกรรมและความเหมาะสม (Hardware Analysis)

### ข้อมูลโมเดล: `nvidia/Llama-3.3-70B-Instruct-NVFP4`
* **ขนาดโมเดล:** 70 Billion Parameters
* **การบีบอัด (Quantization):** 4-bit NVFP4 (Optimized via TensorRT Model Optimizer)
* **ขนาดหน่วยความจำที่ต้องการ (VRAM):** ประมาณ **40-42 GB**
* **เงื่อนไขสำคัญ:** ฟอร์แมต NVFP4 จำเป็นต้องใช้กับสถาปัตยกรรมฮาร์ดแวร์ตระกูล **NVIDIA Blackwell** ขึ้นไป เพื่อการเร่งความเร็วระดับฮาร์ดแวร์แบบสมบูรณ์ (Native Hardware Acceleration)

### ข้อมูลฮาร์ดแวร์: `NVIDIA DGX Spark 128G`
* **ชิปประมวลผล:** Grace Blackwell (GB10) รองรับสถาปัตยกรรม Blackwell และชุดคำสั่ง FP4/NVFP4 100%
* **สถาปัตยกรรม CPU:** ARM (aarch64)
* **หน่วยความจำ:** 128 GB Unified Memory (LPDDR5x)

**🎯 บทสรุปความเข้ากันได้:** โมเดลใช้พื้นที่เพียง ~42GB จาก 128GB ทำให้เหลือพื้นที่หน่วยความจำอีกกว่า 80GB สำหรับรันระบบปฏิบัติการ และทำระบบ **KV Cache** เพื่อรองรับ Context Length ที่ยาวมาก (รองรับสูงสุด 32k/128k) และได้ Throughput ที่สูงเป็นพิเศษ

---

## ⚙️ 2. สิ่งที่ต้องเตรียมก่อนเริ่มติดตั้ง (Prerequisites & Troubleshooting)

เพื่อให้ระบบสามารถเข้าถึง GPU บนคอนเทนเนอร์และรองรับ CPU สถาปัตยกรรม ARM ได้ จะต้องเตรียมระบบตามขั้นตอนต่อไปนี้

### 2.1 แก้ไขสิทธิ์ Docker Daemon (สำหรับข้อผิดพลาด Permission Denied)
หากพบปัญหาผู้ใช้ไม่มีสิทธิ์เข้าถึง Docker สั่งงาน ให้เพิ่ม User เข้ากลุ่ม `docker`:

```bash
sudo groupadd docker
sudo usermod -aG docker $USER
newgrp docker

```

### 2.2 ติดตั้ง NVIDIA Container Toolkit (สำหรับข้อผิดพลาด Unknown Runtime: nvidia)

จำเป็นต้องติดตั้งตัวแปลสิทธิ์เพื่อให้ Docker มองเห็น GPU ของ Blackwell:

```bash
# 1. นำเข้า GPG Key ของ NVIDIA
curl -fsSL [https://nvidia.github.io/libnvidia-container/gpgkey](https://nvidia.github.io/libnvidia-container/gpgkey) | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \\
  && curl -s -L [https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list](https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list) | \\
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \\
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# 2. อัปเดตแพ็กเกจและติดตั้ง
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit

# 3. ตั้งค่า Docker ให้รู้จัก Runtime และรีสตาร์ทบริการ
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

```

---

## 🚀 3. ขั้นตอนการ Deploy ด้วย Docker Compose

### 3.1 การจัดเตรียมไฟล์คอนฟิก

สร้างไฟล์ชื่อ `docker-compose-llama33.yml` และใส่คอนฟิกูเรชันดังต่อไปนี้:

```yaml
services:
  vllm-llama33-nvfp4:
    # ใช้ image สถาปัตยกรรม ARM (aarch64) สำหรับชิป Grace Blackwell
    image: vllm/vllm-openai:nightly-aarch64
    container_name: llama33-nvfp4-server
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ipc: host
    ports:
      - "8000:8000"
    volumes:
      # เก็บโมเดลไว้ในเครื่องโฮสต์เพื่อไม่ต้องดาวน์โหลดใหม่เมื่อรีสตาร์ท
      - ./hf_cache:/root/.cache/huggingface
    environment:
      - HUGGING_FACE_HUB_TOKEN=$${HF_TOKEN:-}
    command: >
      --model nvidia/Llama-3.3-70B-Instruct-NVFP4
      --quantization modelopt
      --max-model-len 32768
      --gpu-memory-utilization 0.9

```

### 3.2 คำสั่งสั่งรันระบบ

กำหนดสิทธิ์ Hugging Face Token (หากโมเดลต้องการสิทธิ์ดาวน์โหลด) และสั่งรันแบบ Background:

```bash
export HF_TOKEN="your_huggingface_token_here"
docker compose -f docker-compose-llama33.yml up -d

```

### 3.3 การตรวจสอบสถานะการทำงาน (Logs)

เนื่องจากโมเดลมีขนาดใหญ่ (~40GB+) สามารถติดตามสถานะดาวน์โหลดและการโหลดเข้า VRAM ได้ผ่านคำสั่ง:

```bash
docker logs -f llama33-nvfp4-server

```

*ออกจากการดู Log ให้กด `Ctrl + C` (คอนเทนเนอร์ยังทำงานต่อด้านหลัง)*

---

## 🔌 4. แนวทางการใช้งานและทดสอบ API (Verification)

เมื่อเซิร์ฟเวอร์รันสมบูรณ์แล้ว ตัว vLLM จะเปิดบริการในรูปแบบ **OpenAI-compatible API** ที่พอร์ต `8000` สามารถทดสอบการเรียกใช้งานผ่าน `curl` ได้ดังนี้:

```bash
curl http://localhost:8000/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "nvidia/Llama-3.3-70B-Instruct-NVFP4",
    "messages": [
      {"role": "user", "content": "สวัสดีครับ ช่วยแนะนำตัวหน่อย"}
    ],
    "temperature": 0.7
  }'

```

---
ผู้จัดทำ: ทีมวิศวกรรมระบบปัญญาประดิษฐ์ (AI Platform Engineering Team)
