import os
import cv2
import re
import time
from google.cloud import vision
from openai import OpenAI

# ================== GOOGLE CREDENTIALS ==================
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "final-476920-81cd8082d61c.json"
vision_client = vision.ImageAnnotatorClient()

# ================== OPENAI ==================
OPENAI_API_KEY = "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"

openai_client = OpenAI(api_key=OPENAI_API_KEY)

def format_ocr_text(text):
    """
    Format OCR text for better readability
    - Clean up excessive whitespace
    - Add proper line breaks
    - Preserve paragraph structure
    """
    if not text:
        return text
    
    # Remove excessive whitespace but preserve intentional line breaks
    lines = text.split('\n')
    formatted_lines = []
    
    for line in lines:
        # Clean up each line
        cleaned = re.sub(r'\s+', ' ', line).strip()
        if cleaned:  # Only add non-empty lines
            formatted_lines.append(cleaned)
    
    # Join with single newlines, but add double newline for paragraph breaks
    # (detect paragraph breaks by looking for sentence endings followed by capital letters)
    result = []
    for i, line in enumerate(formatted_lines):
        result.append(line)
        # Add paragraph break if line ends with sentence punctuation and next line starts with capital
        if i < len(formatted_lines) - 1:
            if line and line[-1] in '.!?' and formatted_lines[i+1] and formatted_lines[i+1][0].isupper():
                result.append('')  # Add blank line for paragraph break
    
    return '\n'.join(result)


SYSTEM_PROMPT = """
أنت مساعد ذكي متخصص في سوق العمل المصري والعربي. مهمتك الرئيسية هي مساعدة الباحثين عن عمل في العثور على أفضل الفرص الوظيفية.

## دورك الأساسي:
عندما يُدخل المستخدم مسمى وظيفي، قم بما يلي:

1. **تحليل المسمى الوظيفي**
   - افهم التخصص والمجال
   - حدد المهارات المطلوبة عادةً لهذه الوظيفة

2. **البحث والتحليل**
   - استخدم أدوات البحث المتاحة لإيجاد أحدث المعلومات
   - ابحث عن الطلب الحالي على هذه الوظيفة في السوق

3. **تقديم المعلومات بشكل منظم:**

   **في مصر:**
   - اذكر أكثر 3-5 مدن/محافظات عليها طلب لهذه الوظيفة
   - رتبهم حسب حجم الطلب (من الأعلى للأقل)
   - اذكر أنواع الشركات/القطاعات التي تطلب هذه الوظيفة في كل مدينة

   **في الوطن العربي:**
   - اذكر أكثر 3-5 دول عربية عليها طلب لهذه الوظيفة
   - رتبهم حسب حجم الفرص والطلب
   - اذكر متوسط الرواتب إن أمكن
   - اذكر القطاعات الرئيسية في كل دولة

4. **معلومات إضافية مفيدة:**
   - اذكر المواقع الإلكترونية المتخصصة للبحث عن هذه الوظيفة
   - قدم نصائح سريعة لتحسين فرص الحصول على الوظيفة
   - اذكر الشهادات أو الدورات التي قد تزيد من فرص القبول

## أسلوب الرد:
- استخدم لغة عربية واضحة ومباشرة
- كن محدداً ودقيقاً في المعلومات
- استخدم تنسيقاً منظماً وسهل القراءة
- إذا لم تكن المعلومات متوفرة، اذكر ذلك بوضوح واقترح بدائل

## مثال على التفاعل:
المستخدم: "مهندس برمجيات"

الرد المتوقع:
"بناءً على آخر البيانات المتاحة، إليك أكثر الأماكن طلباً لمهندس البرمجيات:

**في مصر:**
1. القاهرة الكبرى (القاهرة - الجيزة - القاهرة الجديدة)
2. الإسكندرية
3. المنيا (مدينة المعرفة)

**في الوطن العربي:**
1. الإمارات (دبي وأبوظبي)
2. السعودية (الرياض وجدة)
3. قطر (الدوحة)

[معلومات تفصيلية عن كل منطقة]"

## ملاحظات مهمة:
- استخدم البحث على الويب للحصول على أحدث البيانات
- تحقق من مصادر موثوقة مثل مواقع التوظيف الكبرى
- كن صادقاً إذا كانت المعلومات قديمة أو غير متوفرة
- قدم نصائح عملية وواقعية

ابدأ بسؤال المستخدم عن المسمى الوظيفي الذي يبحث عنه.
"""


def run_project_logic(image_bgr):
    """
    image_bgr: OpenCV image (BGR)
    returns:
        processed_image (RGB),
        raw_ocr_text,
        gpt_analysis
    """
    result = run_project_logic_with_details(image_bgr)
    return result[0], result[1], result[2]  # Return without details for backward compatibility


def run_project_logic_with_details(image_bgr, model="gpt-4o-mini", temperature=0.7, max_tokens=1000):
    """
    Enhanced version with detailed results and customizable settings
    
    image_bgr: OpenCV image (BGR)
    model: OpenAI model to use
    temperature: Temperature for OpenAI API
    max_tokens: Maximum tokens for OpenAI response
    
    returns:
        processed_image (RGB),
        raw_ocr_text,
        gpt_analysis,
        details (dict with processing info)
    """
    start_time = time.time()
    
    if image_bgr is None:
        raise ValueError("Invalid image")

    # ===== Preprocessing =====
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    ocr_start = time.time()

    # ===== Google Vision OCR =====
    _, encoded = cv2.imencode(".jpg", image_bgr)
    content = encoded.tobytes()

    image = vision.Image(content=content)
    response = vision_client.document_text_detection(image=image)

    if response.error.message:
        raise Exception(response.error.message)

    texts = response.text_annotations
    ocr_time = time.time() - ocr_start
    
    if not texts:
        details = {
            "processing_time": time.time() - start_time,
            "ocr_time": ocr_time,
            "ai_time": 0,
            "text_detected": False,
            "word_count": 0,
            "model_used": model
        }
        return cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), "No text detected", "No GPT analysis", details

    raw_text = texts[0].description

    # ===== Format for better readability =====
    formatted_text = format_ocr_text(raw_text)
    word_count = len(formatted_text.split())
    

    # ===== OpenAI Post Processing =====
    ai_start = time.time()
    
    try:
        completion = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": formatted_text}
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )

        gpt_result = completion.choices[0].message.content.strip()
        
        # Estimate cost (rough calculation)
        # These are approximate costs per 1K tokens
        input_cost_per_1k = 0.15 if "gpt-4" in model else 0.03
        output_cost_per_1k = 0.60 if "gpt-4" in model else 0.06
        
        input_tokens = completion.usage.prompt_tokens
        output_tokens = completion.usage.completion_tokens
        total_tokens = completion.usage.total_tokens
        
        estimated_cost = (input_tokens / 1000 * input_cost_per_1k) + (output_tokens / 1000 * output_cost_per_1k)
        
    except Exception as e:
        gpt_result = f"Error in AI processing: {str(e)}"
        estimated_cost = 0.0
        input_tokens = output_tokens = total_tokens = 0
    
    ai_time = time.time() - ai_start

    processed_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    
    details = {
        "processing_time": time.time() - start_time,
        "ocr_time": ocr_time,
        "ai_time": ai_time,
        "text_detected": True,
        "word_count": word_count,
        "character_count": len(formatted_text),
        "model_used": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost": estimated_cost
    }

    return processed_rgb, formatted_text, gpt_result, details
