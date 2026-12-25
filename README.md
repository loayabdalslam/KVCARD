<div align="center">

# Surgy Latent Cartridge (`.kvcart`) — أخبار العالم حتى 25-12-2026

**Zero-Training · Zero-Weight-Edit (`ΔW = 0.0000`) · Plug & Eject (`0.0%` residual leak)**

![Format](https://img.shields.io/badge/format-surgy--kvcart--v1-0ea5e9?style=for-the-badge)
![Weight Mutation](https://img.shields.io/badge/%CE%94W-0.0000%20(read--only)-22c55e?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3.9%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)
![Deps](https://img.shields.io/badge/dependencies-numpy%20only-f59e0b?style=for-the-badge)
![Snapshot](https://img.shields.io/badge/world%20news-up%20to%202026--12--25-8b5cf6?style=for-the-badge)

سكربت واحد بسيط يختصر فكرة **Surgy Latent Cartridge** كاملةً، مع كارترج جاهز للتجربة فوراً على **أي موديل ذكاء اصطناعي** (Ollama / OpenAI / LM Studio / OpenRouter / أي API متوافق) باسم **«اخبار العالم حتي تاريخ 25-12-2026»**.

</div>

---

## المحتويات

- [الفكرة باختصار](#الفكرة-باختصار)
- [محتويات الريبو](#محتويات-الريبو)
- [بطاقة الكارترج الجاهز](#بطاقة-الكارترج-الجاهز)
- [التشغيل السريع (Quickstart)](#التشغيل-السريع-quickstart)
- [تجربته على أي موديل خاص بك](#تجربته-على-أي-موديل-خاص-بك)
- [بناء كارترج جديد من أي ملف](#بناء-كارترج-جديد-من-أي-ملف)
- [أمثلة حقيقية من مخرجات التوجيه](#أمثلة-حقيقية-من-مخرجات-التوجيه)
- [ملاحظة هندسية صريحة](#ملاحظة-هندسية-صريحة)

---

## الفكرة باختصار

بدلاً من عمل Fine-Tuning أو إرسال مستند كامل مع كل سؤال، تقوم فكرة **Surgy** بتحويل أي معرفة إلى ملف `.kvcart` مضغوط قابل للتركيب والفصل في لحظة:

```mermaid
flowchart LR
    A["مستند / أخبار (TXT / MD)"] --> B["Chunking + blake2b TF-IDF<br/>aligned to d_model"]
    B --> C["Truncated SVD<br/>(U_r, S_r, V_r) → int8"]
    C --> D["ملف .kvcart مضغوط (gzip)"]
    D --> E["Mount (تركيب في الذاكرة)"]
    Q["سؤال المستخدم (AR / EN)"] --> F["Route top-k slots<br/>65% SVD + 35% Lexical"]
    E --> F
    F --> G["أي LLM (ΔW = 0.0000)"]
    G --> H["Eject (0.0% تسريب)"]
```

1. **لا تدريب (Zero-Training):** ضغط مباشر بالـ SVD في ثوانٍ بدون GPU.
2. **لا تعديل أوزان (`ΔW = 0.0000`):** الموديل الأساسي يظل للقراءة فقط.
3. **توفير كبير في التوكنات:** بدلاً من إرسال المستند كله (~6,700 توكن)، يُرسل فقط أعلى `top-k` slots مرتبطة بالسؤال.
4. **فصل نظيف (Eject):** `cart.eject()` يفرّغ الكارترج بالكامل بدون أي بقايا في السياق.

---

## محتويات الريبو

```text
surgy-world-news-2026/
├── surgy_minimal.py                     # السكربت الكامل (compile / mount / route / ask / eject)
├── cartridges/
│   └── world_news_2026_12_25.kvcart     # كارترج: اخبار العالم حتي تاريخ 25-12-2026
├── data/
│   └── world_news_2026_12_25.md         # المصدر النصي الكامل ثنائي اللغة (AR / EN)
├── .gitignore
└── README.md
```

---

## بطاقة الكارترج الجاهز

| الخاصية | القيمة |
|---|---|
| **الاسم** | `اخبار العالم حتي تاريخ 25-12-2026` |
| **الملف** | `cartridges/world_news_2026_12_25.kvcart` |
| **الصيغة** | `surgy-kvcart-v1` (gzip JSON + `int8` SVD) |
| **الحجم على القرص** | `106.48 KB` |
| **عدد الـ Slots** | `80` slot ثنائي اللغة (عربي + إنجليزي) |
| **المحتوى الخام** | `~6,704` توكن |
| **الأبعاد (`d_model`)** | `1536` |
| **رتبة الـ SVD (`rank`)** | `64` |
| **التباين المفسَّر (Explained Variance)** | `87.69%` |
| **تعديل أوزان الموديل (`ΔW`)** | `0.0000` |

### أبرز الملفات المغطاة حتى 25 ديسمبر 2026

- **يومية ديسمبر 2026 (حتى 25-12-2026):** هدنة عيد الميلاد بين روسيا وأوكرانيا، تطورات مضيق هرمز وناقلات النفط، تصريحات ترامب حول كوبا وباتريوت، القمر البارد العملاق، حالات MERS-CoV في الصين، كارثة منجم كولتي، هجمات اليمن والسعودية، وغزة واليونيفيل.
- **الشرق الأوسط ومصر والعالم العربي:** الحرب الأمريكية الإسرائيلية مع إيران، تغيّر الحكومة في إسرائيل (آيزنكوت)، التباين السعودي الإماراتي، السودان ودارفور، اقتصاد مصر وصندوق النقد (`4.9%–5.1%`)، قناة السويس، والمتحف المصري الكبير (GEM).
- **السياسة العالمية والانتخابات:** اعتقال نيكولاس مادورو، الإغلاق الحكومي الأمريكي القياسي (76 يوماً) وانتخابات التجديد النصفي، أندي بورنهام في بريطانيا، بيتر ماغيار في المجر، بنغلاديش، وموازنة اليابان القياسية.
- **الاقتصاد والطاقة:** أزمة النفط نحو `$120` وسحب `IEA` لـ `400M` برميل، التضخم العالمي (`4.7%`)، الفيدرالي الأمريكي (`4.00%–4.25%`)، والأسهم العالمية.
- **الذكاء الاصطناعي والتكنولوجيا:** OpenAI (`GPT-6 Astra/Sol/Luna`, `GPT-Live 1.2`)، Anthropic (`Claude Opus/Sonnet 5.6`, `Haiku 5.5`)، Google (`Gemini 4`, `Gemini Helium`)، Meta (`Muse` / `Llama 4`)، Nvidia، وضوابط الرقائق والطاقة.
- **العلوم والفضاء ونوبل 2026:** مهمة `NASA Artemis II` (1–10 أبريل 2026)، وجميع الفائزين بجوائز نوبل 2026 (الفيزياء، الطب، الكيمياء، الأدب، السلام، الاقتصاد).
- **المناخ والرياضة والترفيه:** قمة `COP31` في أنطاليا، الكوارث الطبيعية لعام 2026، كأس العالم 2026 (48 منتخباً — فوز إسبانيا)، أولمبياد ميلانو كورتينا الشتوي، إطلاق `Grand Theft Auto VI` (`$3.79B` في اليوم الأول)، وأبرز وفيات العام.

---

## التشغيل السريع (Quickstart)

### 1) المتطلبات

```bash
pip install numpy
```

### 2) اختبار الكارترج مباشرة (بدون API أو GPU)

```bash
python surgy_minimal.py
```

### 3) توجيه سؤال محدد (عربي أو إنجليزي)

```bash
python surgy_minimal.py --query "أخبار يوم 23 و 25 ديسمبر 2026 ومضيق هرمز" --top-k 3
python surgy_minimal.py --query "Who won the 2026 Nobel Prize in Physics?" --top-k 2
python surgy_minimal.py --query "نمو الاقتصاد المصري والمتحف المصري الكبير 2026" --top-k 2
```

---

## تجربته على أي موديل خاص بك

### Ollama (محلي)

```bash
python surgy_minimal.py \
  --query "ملخص أهم أحداث ديسمبر 2026؟" \
  --ask \
  --model qwen2.5-coder:0.5b
```

### OpenAI / OpenRouter / Groq / أي API متوافق مع OpenAI

```bash
export OPENAI_API_KEY="sk-..."
python surgy_minimal.py \
  --query "What were the biggest AI releases in 2026?" \
  --ask \
  --api-base "https://api.openai.com/v1/chat/completions" \
  --model "gpt-4o-mini"
```

### LM Studio (محلي)

```bash
python surgy_minimal.py \
  --query "ما نتيجة قمة COP31 في أنطاليا؟" \
  --ask \
  --api-base "http://127.0.0.1:1234/v1/chat/completions" \
  --model "local-model"
```

### داخل كود Python مباشرة

```python
from surgy_minimal import SurgyCartridge

# 1. Mount (تركيب)
cart = SurgyCartridge().mount("cartridges/world_news_2026_12_25.kvcart")

# 2. Route top-k slots only (توفير توكنات ضخم)
slots = cart.route("من فاز بكأس العالم 2026؟", top_k=3)

# 3. Ask any model (ΔW = 0.0000)
system_prompt, hits = cart.build_system_prompt("من فاز بكأس العالم 2026؟", top_k=3)
# أو مباشرة عبر Ollama / OpenAI-compatible:
# reply, hits = cart.ask("من فاز بكأس العالم 2026؟", model="gemma3:1b")

# 4. Eject (فصل نظيف — 0.0% تسريب)
cart.eject()
```

---

## بناء كارترج جديد من أي ملف

```bash
python surgy_minimal.py \
  --compile path/to/your_notes.md \
  --name "My Custom Cartridge" \
  --out cartridges/my_custom.kvcart \
  --d-model 1536 \
  --rank 64
```

---

## أمثلة حقيقية من مخرجات التوجيه

مأخوذة مباشرة من تشغيل `surgy_minimal.py` على الكارترج المرفق:

| السؤال | أعلى Slot مسترجع | Score |
|---|---|---:|
| `أخبار ديسمبر 23 و 25 2026 مضيق هرمز` | `[Slot 9]` ناقلات النفط في هرمز والعراق والسعودية (23 ديسمبر 2026) | `0.3480` |
| `من فاز بجائزة نوبل في الفيزياء 2026؟` | `[Slot 62]` فرانسيس هالزن (`IceCube`) | `0.3741` |
| `What were GTA VI day-one sales?` | `[Slot 77]` `$3.79B` day-one, `32.5M` pre-orders, `99` Metacritic | `0.5559` |
| `نمو الاقتصاد المصري والمتحف المصري الكبير 2026` | `[Slot 31]` المتحف المصري الكبير وقناة السويس + `[Slot 29]` نمو `4.9%–5.1%` | `0.4851` |
| `COP31 Antalya climate summit outcome` | `[Slot 70]` Nov 9–22 Antalya summit ended without final pact | `0.5596` |
| `OpenAI GPT-6 Anthropic Claude 5.6 Google Gemini 2026` | `[Slots 56, 55, 54]` Google, Anthropic, OpenAI 2026 releases | `0.3518` |

---

## ملاحظة هندسية صريحة

ملف `.kvcart` يستخدم **signed `blake2b` TF-IDF projection** متوافق مع `d_model` + ضغط `int8` لـ Truncated SVD (`U_r, S_r, V_r`) + `anchors` نصية مضغوطة — أي أنه يقدّم **توجيه واسترجاع دلالي/معجمي خفيف جداً (Zero-Training Slot Routing)** وليس أوزان LoRA أو `past_key_values` حقيقية مستخرجة من داخل طبقات موديل معين.

الميزة العملية لذلك أن **نفس الكارترج يشتغل مباشرةً على أي موديل** (محلي أو سحابي، أي حجم، أي معمارية) بدون تعديل أوزانه (`ΔW = 0.0000`) وبأقل استهلاك ممكن للتوكنات.

---

<div align="center">

Built with **Surgy `.kvcart`** · Snapshot date: **2026-12-25**

</div>
