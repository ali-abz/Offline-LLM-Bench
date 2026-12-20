"""Matched offline search tasks with two relevant passages and two hard negatives per intent."""
import math
import random
from statistics import mean

from .runtime import WorkerError

VERSION = "retrieval-challenge-v1"
# Canonical query, paraphrase, complete answer, useful partial answer, two near misses.
PAIRS = (
    (("When and where can I return a book after closing?", "Library shut. Where do late returns go and when?",
      "The east drop box accepts books all night.", "Return borrowed books at the east entrance.",
      "Pick up reserved books at the east entrance.", "The west desk accepts returns only during opening hours."),
     ("بعد از تعطیلی کجا و چه زمانی کتاب را پس بدهم؟", "کتابخونه بسته‌ست، کی و کجا کتابمو تحویل بدم؟",
      "صندوق شرقی تمام شب کتاب امانتی را پس می‌گیرد.", "بازگشت کتاب امانتی در ورودی شرق انجام می‌شود.",
      "کتاب رزروشده را از ورودی شرق بگیرید.", "میز غربی فقط در ساعات کار کتاب پس می‌گیرد.")),
    (("Which platform and time for train 52?", "Departure details for rail service fifty-two",
      "Train 52 leaves platform 7 at 09:15.", "Service 52 departs at a quarter past nine in the morning.",
      "Train 25 leaves platform 7 at 09:15.", "Train 52 arrives at platform 3 at noon."),
     ("قطار ۵۲ از کدام سکو و چه ساعتی حرکت می‌کند؟", "زمان و سکوی حرکت قطار 52 چیه؟",
      "قطار ۵۲ ساعت ۹:۱۵ از سکوی هفت حرکت می‌کند.", "حرکت قطار ۵۲ ساعت نه و ربع صبح است.",
      "قطار ۲۵ ساعت ۹:۱۵ از سکوی هفت حرکت می‌کند.", "قطار ۵۲ ظهر به سکوی سه می‌رسد.")),
    (("How long and at what temperature should I bake rye bread?", "Oven settings and duration for a rye loaf",
      "Bake the rye loaf for 35 minutes at 200 degrees Celsius.", "Rye bread needs a 200 degree oven.",
      "Bake wheat bread for 35 minutes.", "Leave rye dough to rest for one hour before baking."),
     ("نان چاودار را چند دقیقه و با چه دمایی بپزم؟", "زمان و درجهٔ فر واسه پخت نون چاودار",
      "نان چاودار را ۳۵ دقیقه در ۲۰۰ درجهٔ سانتی‌گراد بپزید.", "دمای فر برای نان چاودار ۲۰۰ درجه است.",
      "نان گندم را ۳۵ دقیقه بپزید.", "خمیر چاودار را پیش از پخت یک ساعت استراحت دهید.")),
    (("How can I cancel an unshipped order and get my money back?", "Need a refund before dispatch. What do I do?",
      "Cancel in the cart before dispatch for an automatic refund.", "An order awaiting dispatch can be cancelled in your cart.",
      "After delivery, return the product for a refund.", "Cancel newsletter delivery in account settings."),
     ("سفارش ارسال‌نشده را چطور لغو کنم و پولم را پس بگیرم؟", "هنوز نفرستادن، چجوری سفارشو کنسل کنم که پولم برگرده؟",
      "پیش از ارسال از سبد خرید لغو کنید تا وجه خودکار برگردد.", "سفارش در انتظار ارسال از سبد خرید قابل لغو است.",
      "پس از تحویل، کالا را برای بازپرداخت مرجوع کنید.", "ارسال خبرنامه را در تنظیمات حساب لغو کنید.")),
    (("Where and when is the Tuesday ceramics class for children?", "Tuesday pottery lesson for kids, venue and start time",
      "Children's pottery starts Tuesday at four in room B.", "The children's Tuesday clay workshop is in room B.",
      "Tuesday ceramics for adults begins at six.", "Children's drawing starts Tuesday at four in room A."),
     ("کلاس سفال کودکان سه‌شنبه کجا و ساعت چند است؟", "زمان و جای کارگاه گل‌بازی بچه‌ها تو سه شنبه",
      "سفال کودکان سه‌شنبه ساعت چهار در اتاق ب شروع می‌شود.", "کارگاه گل کودکان سه‌شنبه در اتاق ب است.",
      "سفال بزرگسالان سه‌شنبه ساعت شش آغاز می‌شود.", "نقاشی کودکان سه‌شنبه ساعت چهار در اتاق الف است.")),
    (("What is the weight limit and fee for domestic cabin bags?", "How heavy can my carry-on be on a local flight and what does it cost?",
      "One domestic cabin bag up to five kilograms is free.", "Domestic hand luggage may weigh up to 5 kg.",
      "Checked domestic luggage up to twenty kilograms is free.", "International hand luggage has a seven kilogram limit."),
     ("حد وزن و هزینهٔ بار دستی پرواز داخلی چیست؟", "تو پرواز داخل کشور چند کیلو می‌تونم ببرم تو کابین و چقدر می‌شه؟",
      "یک کیف کابین تا پنج کیلو در پرواز داخلی رایگان است.", "حداکثر وزن بار دستی داخلی ۵ کیلوگرم است.",
      "بار تحویلی داخلی تا بیست کیلو رایگان است.", "بار دستی پرواز خارجی هفت کیلو مجاز است.")),
    (("Which entrance has a wheelchair ramp and how late is it open?", "Accessible door for wheelchair users and closing hour",
      "The south ramp admits wheelchairs until 20:00.", "The accessible entrance is on the south side.",
      "The north entrance has stairs and closes at eight.", "Borrow wheelchairs at reception until noon."),
     ("کدام ورودی رمپ ویلچر دارد و تا کی باز است؟", "با صندلی چرخ‌دار از کدوم در و تا چه ساعتی می‌شه رفت؟",
      "رمپ جنوبی تا ساعت ۲۰ برای ورود ویلچر باز است.", "ورودی مناسب صندلی چرخ‌دار در ضلع جنوبی است.",
      "ورودی شمال پله دارد و ساعت هشت بسته می‌شود.", "تا ظهر از پذیرش ویلچر امانت بگیرید.")),
    (("What is the student monthly fare and what ID is needed?", "Price and proof for a one-month student pass",
      "The student monthly pass costs 45 credits with a campus card.", "Students need their campus card for the monthly pass.",
      "The adult monthly pass costs 90 credits.", "An annual student pass costs 450 credits."),
     ("هزینه و مدرک لازم برای کارت ماهانهٔ دانشجویی چیست؟", "کارت یه ماهه دانشجویی چنده و چی باید نشون بدم؟",
      "کارت ماهانهٔ دانشجو با ارائهٔ کارت دانشگاه ۴۵ واحد هزینه دارد.", "برای اشتراک ماهانهٔ دانشجویی کارت دانشگاه لازم است.",
      "کارت عادی ماهانه ۹۰ واحد هزینه دارد.", "کارت سالانهٔ دانشجویان ۴۵۰ واحد است.")),
    (("How often and where should I water basil seedlings?", "Basil sprouts watering frequency and location on the plant",
      "Water young basil daily at the roots.", "Apply water to the base of young basil plants.",
      "Water mature basil twice a week.", "Spray mint leaves every morning."),
     ("نشای ریحان را هر چند وقت و از کجا آبیاری کنم؟", "به جوانه‌های ریحون چند وقت یه بار و کجاش آب بدم؟",
      "نشای ریحان را هر روز از ناحیهٔ ریشه آب بدهید.", "آب را پای بوته‌های جوان ریحان بریزید.",
      "ریحان بالغ را هفته‌ای دو بار آب دهید.", "هر صبح روی برگ نعنا آب بپاشید.")),
    (("How can I recover deleted photos and for how long?", "Where do erased pictures go and when do they expire?",
      "Restore photos from Trash within 30 days.", "Deleted pictures can be restored from Trash.",
      "Deleted messages stay in Trash for a day.", "Back up photos every seven days."),
     ("چگونه و تا چند روز می‌توان عکس‌های حذف‌شده را بازیابی کرد؟", "عکس پاک شده رو از کجا تا کی می‌شه برگردوند؟",
      "عکس‌ها را تا ۳۰ روز از سطل زباله برگردانید.", "تصویر حذف‌شده از سطل زباله قابل بازیابی است.",
      "پیام حذف‌شده یک روز در سطل زباله می‌ماند.", "هر هفت روز از عکس‌ها پشتیبان بگیرید.")),
    (("When and to which department was file A17 sent?", "Destination and transfer date of record A17",
      "File A17 went to Finance on Monday.", "Finance received record A17.",
      "A71 was sent to Finance on Tuesday.", "A17 originated in Engineering last week."),
     ("پروندهٔ A17 کی و به کدام واحد فرستاده شد؟", "مقصد و روز ارجاع پرونده A17 چی بود؟",
      "پروندهٔ A17 دوشنبه به امور مالی رفت.", "امور مالی پروندهٔ A17 را دریافت کرد.",
      "پروندهٔ A71 سه‌شنبه به امور مالی رفت.", "پروندهٔ A17 هفتهٔ پیش در واحد فنی تشکیل شد.")),
    (("How can I get a ticket without internet and what does it cost?", "Offline ticket purchase location and price",
      "Buy a paper ticket at the kiosk for two credits.", "Paper tickets are sold at the kiosk.",
      "Buy online tickets in the app for one credit.", "The kiosk sells maps for two credits."),
     ("بدون اینترنت از کجا و به چه قیمتی بلیت بخرم؟", "بلیط آفلاین کجا می‌فروشن و چند درمیاد؟",
      "بلیت کاغذی را از دکه به قیمت دو واحد بخرید.", "دکه بلیت کاغذی می‌فروشد.",
      "بلیت اینترنتی را با یک واحد از برنامه بخرید.", "دکه نقشه را دو واحد می‌فروشد.")),
)


def unit(vector):
    if not vector or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
        raise WorkerError("Invalid embedding vector")
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise WorkerError("Zero or invalid embedding norm")
    return [v/norm for v in vector]


def rank(query, documents, grades):
    scores = [sum(a*b for a, b in zip(query, doc, strict=True)) for doc in documents]
    if max(scores) - min(scores) < 1e-10:
        raise WorkerError("Collapsed embedding scores: all documents have the same similarity")
    # Conservative tie handling avoids rewarding the stored fixture order.
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], grades[i]))
    relevant = [i for i in order if grades[i]]
    positions = [order.index(i)+1 for i in relevant]
    dcg = sum((2**grades[i]-1)/math.log2(j+2) for j, i in enumerate(order[:5]))
    ideal = sum((2**v-1)/math.log2(j+2) for j, v in enumerate(sorted(grades, reverse=True)[:5]))
    return dict(rank=positions[0], hit1=int(positions[0] == 1), reciprocal=1/positions[0],
                recall5=sum(r <= 5 for r in positions)/len(positions), ndcg5=dcg/ideal,
                margin=max(scores[i] for i in relevant)-max(s for s,g in zip(scores, grades) if not g),
                indices=order[:5], top_scores=[scores[i] for i in order[:5]])


def challenge(worker, bilingual, embed):
    languages = ["en", "fa"] if bilingual else ["en"]
    order = list(range(4*len(PAIRS)))
    random.Random(305).shuffle(order)
    bank = {}
    for lang, tag in enumerate(languages):
        docs = [PAIRS[i//4][lang][2+i%4] for i in order]
        prompts = [q for pair in PAIRS for q in pair[lang][:2]]
        vectors = embed(worker, docs + prompts)
        bank[tag] = docs, vectors[:len(docs)], prompts, vectors[len(docs):]
    rows, results = [], []
    for source, (_, _, prompts, vectors) in bank.items():
        for target, (texts, documents, _, _) in bank.items():
            direction = source + " → " + target
            cases = []
            for j, (prompt, query) in enumerate(zip(prompts, vectors, strict=True)):
                grades = [(2, 1, 0, 0)[i%4] if i//4 == j//2 else 0 for i in order]
                result = rank(query, documents, grades)
                indices = result.pop("indices")
                cases.append(dict(result, direction=direction, prompt=prompt, variant="paraphrase" if j%2 else "original",
                                  expected=texts[grades.index(2)], partial=texts[grades.index(1)],
                                  top=[texts[i] for i in indices], relevance=[grades[i] for i in indices]))
            rows.extend(cases)
            original, paraphrase = cases[::2], cases[1::2]
            results.append(dict(direction=direction, count=len(cases),
                                **{k: mean(c[k] for c in cases) for k in ("hit1","reciprocal","recall5","ndcg5","margin")},
                                paraphrase_drop=mean(a["hit1"]-b["hit1"] for a,b in zip(original,paraphrase)),
                                both_hit=mean(a["hit1"]*b["hit1"] for a,b in zip(original,paraphrase))))
    return dict(suite=VERSION, queries=rows, directions=results, document_count=len(order))
