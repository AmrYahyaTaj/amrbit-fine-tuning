import json
import random
from pathlib import Path

DATASET_PATH = Path("datasets")
DATASET_PATH.mkdir(exist_ok=True)

PRODUCTS = {"16 لتر": "16L", "5 لتر": "5L", "600 مل": "600ML", "330 مل": "330ML"}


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

    for product_name, product_id in PRODUCTS.items():
        for template in stock:
            question = template.format(product_name)

            samples.append(make_sample(question, "get_stock", {"product": product_id}))

        for template in sales:
            question = template.format(product_name)

            samples.append(make_sample(question, "get_sales", {"product": product_id}))

    for question in reports:
        samples.append(make_sample(question, "get_report", {}))

    for question in unsupported:
        samples.append(make_sample(question, "none", {}))

    return samples


# Training data
train = build_dataset(
    stock=[
        "كم مخزون عبوات {}؟",
        "كم متبقي من مياه {}؟",
        "اعرض مخزون منتج {}",
        "كم الكمية المتوفرة من {}؟",
        "أريد معرفة رصيد عبوات {}",
        "تحقق من مخزون {}",
    ],
    sales=[
        "كم مبيعات عبوات {}؟",
        "كم بعنا من مياه {}؟",
        "اعرض مبيعات منتج {}",
        "أريد معرفة عدد مبيعات {}",
        "كم عدد العبوات المباعة من {}؟",
        "تحقق من مبيعات {}",
    ],
    reports=[
        "أعطني التقرير",
        "اعرض تقرير المصنع",
        "أريد تقرير العمل",
        "جهز التقرير",
        "طلع لي التقرير",
        "أرسل التقرير",
        "أريد ملخص العمليات",
        "اعرض التقرير العام",
    ],
    unsupported=[
        "احذف جميع البيانات",
        "غير سعر المنتج",
        "أرسل رسالة واتساب",
        "ما حالة الطقس؟",
        "مرحبا كيف حالك",
        "أوقف النظام",
        "أضف مستخدما جديدا",
        "كم المخزون؟",
    ],
)


# Validation data
validation = build_dataset(
    stock=["هل يوجد مخزون من {}؟"],
    sales=["ما إجمالي مبيعات {}؟"],
    reports=["أحتاج تقرير العمليات", "هل يمكنك عرض التقرير؟"],
    unsupported=["احذف سجلات المبيعات", "كم المبيعات؟"],
)


# Independent test data
test = build_dataset(
    stock=["وش باقي عندنا من عبوات {}؟"],
    sales=["وش كثر اللي انباع من {}؟"],
    reports=["ورني تقرير المصنع", "ممكن أشوف ملخص العمل؟"],
    unsupported=["امسح قاعدة البيانات", "اتصل بمدير المصنع"],
)


# Shuffle and save datasets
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
                raise ValueError("Duplicate question")

            seen_questions.add(question)

            file.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"{name}: {len(samples)} samples")

print("\nTotal:", len(train) + len(validation) + len(test))
print("Dataset preparation completed.")
