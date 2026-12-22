import json
import random
from pathlib import Path

DATASET_PATH = Path("datasets_v2")
DATASET_PATH.mkdir(exist_ok=True)

PRODUCTS = {"16 لتر": "16L", "5 لتر": "5L", "600 مل": "600ML", "330 مل": "330ML"}

REPORT_CONTEXTS = ["المصنع", "العمل", "العمليات", "الإنتاج"]


def make_sample(question, tool, arguments):

    answer = {"tool": tool, "arguments": arguments}

    return {
        "messages": [
            {"role": "user", "content": f"صنف الطلب التالي: {question}"},
            {
                "role": "assistant",
                "content": json.dumps(
                    answer, ensure_ascii=False, separators=(",", ":")
                ),
            },
        ]
    }


def build_dataset(stock, sales, reports, unsupported):

    samples = []

    for name, product_id in PRODUCTS.items():
        for template in stock:
            samples.append(
                make_sample(template.format(name), "get_stock", {"product": product_id})
            )

        for template in sales:
            samples.append(
                make_sample(template.format(name), "get_sales", {"product": product_id})
            )

        for template in unsupported:
            samples.append(make_sample(template.format(name), "none", {}))

    for context in REPORT_CONTEXTS:
        for template in reports:
            samples.append(make_sample(template.format(context), "get_report", {}))

    return samples


# Training dataset: 256 samples

train = build_dataset(
    stock=[
        "كم مخزون عبوات {}؟",
        "وش باقي من {}؟",
        "كم حبة عندنا من {}؟",
        "كم متوفر بالمستودع من {}؟",
        "أبغى أعرف رصيد {}",
        "عندنا قوارير {}؟",
        "كم المتبقي من {}؟",
        "شيك على مخزون {}",
        "ورني الكمية المتاحة من {}",
        "هل باقي شيء من {}؟",
        "كم عندنا حاليًا من {}؟",
        "وش وضع مخزون {}؟",
        "عطني عدد عبوات {} المتوفرة",
        "تحقق من رصيد {}",
        "كم حبه متوفره من {}؟",
        "أريد كمية {} الموجودة",
    ],
    sales=[
        "كم مبيعات عبوات {}؟",
        "كم بعنا من {}؟",
        "وش كثر بعنا من {}؟",
        "كم حبة مشينا من {}؟",
        "كم عبوة انباعت من {}؟",
        "كم اشتروا العملاء من {}؟",
        "عطني عدد مبيعات {}",
        "أبغى أعرف الكمية المباعة من {}",
        "شيك على مبيعات {}",
        "وش مبيعاتنا من {}؟",
        "كم حبة بيعنا من {}؟",
        "ورني مبيعات {}",
        "احسب عدد العبوات المباعة من {}",
        "كم صرفنا للعملاء من {}؟",
        "ما عدد الوحدات المباعة من {}؟",
        "تحقق من مبيعات {}",
    ],
    reports=[
        "أعطني تقرير {}",
        "اعرض تقرير {}",
        "أبغى ملخص {}",
        "ورني تقرير {}",
        "جهز تقرير {}",
        "طلع لي ملخص {}",
        "أرسل تقرير {}",
        "اعرض ملخص {}",
        "أحتاج تقرير {}",
        "عطني تقرير عن {}",
        "أبي أشوف تقرير {}",
        "استخرج تقرير {}",
        "ممكن تقرير {}؟",
        "أريد ملخصًا عن {}",
        "وش ملخص {}؟",
        "هات تقرير {}",
    ],
    unsupported=[
        "احذف بيانات {}",
        "غير سعر {}",
        "اتصل بمورد {}",
        "أرسل واتساب عن {}",
        "اشتر لي عبوات {}",
        "كم سعر {}؟",
        "صمم إعلانًا عن {}",
        "ترجم اسم منتج {}",
        "أضف منتجًا باسم {}",
        "عدل كمية مخزون {}",
        "أوقف إنتاج {}",
        "افتح كاميرا خط {}",
        "احجز شاحنة لنقل {}",
        "اطبع فاتورة شراء {}",
        "امسح سجلات مبيعات {}",
        "اكتب قصة عن {}",
    ],
)


# Validation dataset: 64 samples

validation = build_dataset(
    stock=[
        "ما كمية {} الموجودة بالمخزن؟",
        "أحتاج أعرف المتوفر من {}",
        "هل لدينا كمية من {}؟",
        "استعلم عن الرصيد الحالي لمنتج {}",
    ],
    sales=[
        "ما إجمالي عدد مبيعات {}؟",
        "كم وحدة تم بيعها من {}؟",
        "أحتاج عدد القطع المباعة من {}",
        "استعلم عن مبيعات منتج {}",
    ],
    reports=[
        "أحتاج ملخصًا عامًا عن {}",
        "هل يوجد تقرير عن {}؟",
        "أظهر لي تقرير {}",
        "أريد الاطلاع على ملخص {}",
    ],
    unsupported=[
        "ألغ طلب شراء {}",
        "احسب تكلفة تصنيع {}",
        "غير اسم منتج {}",
        "احجز موعدًا مع مورد {}",
    ],
)


# Test dataset: 64 samples

test = build_dataset(
    stock=[
        "كم باقي لنا بالمخزن من حجم {}؟",
        "وش الكمية اللي عندنا من {}؟",
        "عدد قوارير {} المتاحة كم؟",
        "أبي أعرف الموجود حاليًا من {}",
    ],
    sales=[
        "كم وحدة راحت للعملاء من {}؟",
        "وش عدد اللي انباع من حجم {}؟",
        "إجمالي الكمية اللي بعناها من {} كم؟",
        "كم حبة اشتراها الزبائن من {}؟",
    ],
    reports=[
        "أبي نظرة عامة على {}",
        "ممكن تعرض لي ملخص {}؟",
        "استعرض التقرير العام عن {}",
        "عطني ملخص وضع {}",
    ],
    unsupported=[
        "احذف حساب مورد {}",
        "ارفع سعر عبوات {}",
        "أنشئ حملة تسويقية لمنتج {}",
        "ابحث عن صور قوارير {}",
    ],
)


# Save datasets

random.seed(42)

splits = {"train": train, "validation": validation, "test": test}

seen_questions = set()

for name, samples in splits.items():
    random.shuffle(samples)

    path = DATASET_PATH / f"{name}.jsonl"

    with path.open("w", encoding="utf-8") as file:
        for sample in samples:
            question = sample["messages"][0]["content"]

            if question in seen_questions:
                raise ValueError(f"Duplicate question: {question}")

            seen_questions.add(question)

            file.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"{name}: {len(samples)} samples")

print("Total:", sum(len(s) for s in splits.values()))
