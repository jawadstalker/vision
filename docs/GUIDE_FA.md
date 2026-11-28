# دستورالعمل پروژه: تخمین فاصله خودرو (۵۰ تا ۵۰۰ متر) با یک دوربین

> همه دستورها در PowerShell و از داخل پوشه پروژه (`C:\Users\203-236\Desktop\vision`) زده می‌شوند.
> فایل‌های پچ (`update-*.zip`) را داخل همین پوشه استخراج کنید (Extract Here) و اگر پرسید، Replace را بزنید.

## ۰. وضعیت فعلی

| بخش | وضعیت |
|---|---|
| کالیبراسیون (داخلی، خارجی، تقریبی) | کد آماده و تست‌شده روی شبیه‌سازی |
| روش اندازه خودرو، روش سطح زمین، Fusion، فیلتر Kalman، شاخص اطمینان | آماده و تست‌شده روی شبیه‌سازی |
| پایپلاین ویدئو (YOLO + ByteTrack)، دمو، ارزیابی | آماده؛ **YOLO واقعی هنوز روی ویدئوی واقعی اجرا نشده** |
| ابزار داده (فریم‌گیری، تقسیم بر اساس ویدئو، آموزش) | آماده؛ آموزش اجرا نشده |
| ابزار داده خودتان (نشانه‌گذاری، ساخت فاصله مرجع، مقایسه فیلترها) | آماده؛ **ابزار کلیک (`mark_markers`) به نمایشگر نیاز دارد و اینجا امتحان نشده** |
| دیتاست عمومی (TruckDrive) | ابزار عمومی آماده؛ **آداپتور اختصاصی منتظر خروجی `inspect_scene`** |
| دقت واقعی روی دوربین شما | هنوز اندازه‌گیری نشده |

## ۱. نصب و بررسی سلامت

```powershell
pip install -r requirements.txt
python -m pytest -q
```
باید همه تست‌ها پاس شوند (الان ۵۶ تست). اگر تستی افتاد، خروجی را بفرستید.

## ۲. مسیر A: تست سریع روی ویدئوی خودتان

بدون کالیبراسیون واقعی، فقط برای دیدن عملکرد:

```powershell
python -m src.calibration.approx --video data\test1.mp4 --hfov 70
python -m src.cli.run_demo --video data\test1.mp4 --weights yolov8s.pt
```
- `--hfov` زاویه دید افقی دوربین (برای موبایل معمولاً ۶۰ تا ۸۵ درجه).
- اگر ارتفاع دوربین و زاویه رو به پایین را می‌دانید: `--camera-height 6.2 --pitch 3` (روش دوم هم فعال می‌شود).
- خروجی: `outputs\demo.mp4` و `outputs\predictions.csv`.
- دقت این حالت به حدس شما از `--hfov` وابسته است.

## ۳. مسیر B: ارزیابی روی دیتاست عمومی (TruckDrive)

مجوز غیرتجاری است (استفاده شخصی و آموزشی مجاز است). حجم کل حدود ۲۸٫۸ ترابایت است؛ **فقط یک صحنه** بگیرید.

۱. در Hugging Face وارد شوید و مجوز را در صفحه `Torc-Robotics/TruckDrive` بپذیرید.
۲. فایل `download_truckdrive.py` را از همان صفحه (تب Files) ذخیره کنید.
۳. دانلود یک صحنه (فقط دوربین، کالیبراسیون و برچسب‌ها):
```powershell
pip install huggingface_hub
hf auth login
python download_truckdrive.py --out D:\TruckDrive --scene scene_28_1 --camera --calibration --annotations --poses --unzip
```
۴. ساختار واقعی فایل‌ها را بخوانید و **فایل خروجی را برای من بفرستید**:
```powershell
python -m src.cli.inspect_scene --scene D:\TruckDrive\scene_28_1
```
خروجی در `outputs\scene_schema.txt` ذخیره می‌شود.
۵. من با آن آداپتور را می‌نویسم و `data\samples.jsonl` ساخته می‌شود.
۶. بعد از آماده‌شدن آداپتور:
```powershell
python -m src.cli.export_samples --samples data\samples.jsonl --class car=0
python -m src.cli.run_samples --samples data\samples.jsonl --mode oracle --bbox-noise-px 1.0
python -m src.cli.evaluate_dataset --gt data\gt --pred outputs\preds
python -m src.cli.compare_filters --gt data\gt --pred outputs\preds
```
- حالت `oracle` از جعبه‌های واقعی دیتاست استفاده می‌کند و فقط **بخش فاصله‌یابی** را می‌سنجد. `--bbox-noise-px` لرزش تشخیص‌دهنده و `--drop-prob 0.3` از دست رفتن ۳۰٪ تشخیص‌ها را شبیه‌سازی می‌کند.
- `--mode yolo --weights ...` همان کار را با تشخیص‌دهنده واقعی می‌کند.

**خواندن گزارش `evaluate_dataset`:**
- `recall`: چند درصد ماشین‌های واقعی پیدا شدند (در بردهای دور معمولاً افت می‌کند).
- `MAPE`: میانگین خطای نسبی فاصله؛ **به تفکیک بازه** نگاه کنید.
- `filtered` در برابر `raw fused`: اثر فیلتر زمانی.
- `Spearman` اطمینان: باید مثبت و واضح باشد.
- `false positives` شامل ماشین‌هایی است که دیتاست برچسب نزده؛ همه‌اش خطای مدل نیست.

**محدودیت‌ها:** روش سطح زمین روی این داده خاموش است (دوربین متحرک و جاده صاف نیست). جعبه‌های دوبعدی از تصویر کردن جعبه سه‌بعدی ساخته می‌شوند و از جعبه تشخیص‌دهنده گشادترند؛ کمی سوگیری انتظار داشته باشید.

## ۴. مسیر C: داده خودتان (برای نتیجه نهایی)

### ۴-۱. ضبط
- دوربین را **ثابت** کنید و رزولوشن را عوض نکنید. ارتفاع دوربین از زمین و **ارتفاع واقعی ماشین هدف** را اندازه بگیرید (`target.height_m` در `configs\config.yaml`).
- حداقل ۳ ویدئوی جدا (بهتر ۱۰ به بالا) در نورها و روزهای مختلف.
- در هر ویدئو ماشین از ۵۰۰ تا ۵۰ متر نزدیک شود (یا برعکس). روی جاده نشانگر (مخروط) در ۵۰، ۱۰۰، ۱۵۰، ۲۰۰، ۳۰۰، ۴۰۰ و ۵۰۰ متر بگذارید و فاصله‌هایشان را با متر لیزری/نقشه‌برداری بنویسید.
- هر بار که ماشین از کنار یک نشانگر رد می‌شود، **زمان ویدئو** را یادداشت کنید (مثلاً با کلاکت صوتی/زمان‌سنج، تا بعداً از روی ویدئو دقیق بخوانید).
- یک ویدئوی ثابت هم بگیرید (بدون ماشین) برای کالیبراسیون خارجی.

### ۴-۲. کالیبراسیون داخلی (صفحه شطرنجی)
```powershell
python -m src.calibration.intrinsic --images data\calib_images --board 9x6 --square 0.025
```
حداقل ۱۰ عکس واضح با زوایای مختلف. خطای RMS زیر ۰٫۵ پیکسل مطلوب است.

### ۴-۳. نشانگرهای زمینی برای کالیبراسیون خارجی
```powershell
python -m src.cli.mark_markers --source data\static.mp4 --time 2.0 --out data\markers.csv
```
۱. روی نقطه‌ای که نشانگر **با زمین تماس دارد** کلیک کنید (پایه مخروط).
۲. پنجره بزرگ‌نمایی باز می‌شود؛ دقیق‌تر کلیک کنید (ESC لغو می‌کند).
۳. در ترمینال فاصله افقی نشانگر تا نقطه زیر دوربین (متر) را بنویسید و Enter بزنید.
کلید `u` آخرین نشانگر را برمی‌گرداند و `q` ذخیره و خروج است. (پنجره‌ها باید روی دسکتاپ باز شوند.)
```powershell
python -m src.calibration.extrinsic --markers data\markers.csv --height 6.2
```
میانگین خطای نشانگرها باید کوچک باشد (چند درصد یا کمتر). اگر نشانگری خطای زیاد دارد، دوباره کلیک کنید یا فاصله‌اش را بررسی کنید.

### ۴-۴. فایل فاصله مرجع (ground truth) هر ویدئو
فایل `data\marks_test1.csv` با زمان و فاصله‌ای که یادداشت کردید:
```
time,distance_m
0:05,500
0:21.5,400
0:38,300
```
```powershell
python -m src.cli.make_gt --marks data\marks_test1.csv --out data\gt_test1.csv --fps 10
```
- اگر فاصله‌هایتان **روی زمین از نقطه زیر دوربین** اندازه گرفته شده‌اند: `--ground-distances --camera-height 6.2 --target-height 1.432` اضافه کنید تا به فاصله مستقیم تا مرکز ماشین تبدیل شوند.
- فاصله بین نشانگرها در زمان خطی درون‌یابی می‌شود؛ پس **نشانگرها را نزدیک به هم و ماشین را با سرعت تقریباً ثابت** برانید. هشدار `gap` یعنی فاصله زمانی بین دو نشانگر زیاد است.

### ۴-۵. برچسب‌گذاری، تقسیم و آموزش
```powershell
python -m src.cli.extract_frames --dir data\raw --every-sec 1
```
با یک ابزار برچسب‌گذاری (مثل CVAT یا Label Studio) فقط کلاس `car` را با فرمت YOLO (کلاس ۰) علامت بزنید و فایل‌های txt را در `data\labeled\<ویدئو>\labels` بگذارید.
```powershell
python -m src.cli.make_dataset
python -m src.cli.train --epochs 100 --batch 8 --device 0
```
بعد در `config.yaml` مسیر `best.pt` را در `detection.weights` بگذارید و `detection.classes` را `[0]` کنید.

### ۴-۶. اجرا، ارزیابی و انتخاب فیلتر
```powershell
python -m src.cli.run_demo --video data\test1.mp4
python -m src.cli.evaluate --gt data\gt_test1.csv --pred outputs\predictions.csv --track-id 1
python -m src.cli.compare_filters --gt data\gt_test1.csv --pred outputs\predictions.csv --track-id 1
```
شماره ترک را از ویدئوی خروجی (`#شماره`) بخوانید. `compare_filters` فیلترهای Median، EMA و چند نوع Kalman را روی همان پیش‌بینی‌ها مقایسه می‌کند. **فقط روی ویدئوهای Validation اجرا کنید** و فیلتر انتخابی را قبل از Test ثابت کنید (تنظیمات در `config.yaml` بخش `distance.filter`).

## ۵. قوانین طلایی

1. **Test را فقط یک بار، در آخر** استفاده کنید. بعد از دیدن نتیجه Test هیچ پارامتری را تغییر ندهید.
2. تقسیم داده **بر اساس ویدئو** است، نه فریم (`make_dataset` همین را رعایت می‌کند و تقسیم را ثابت نگه می‌دارد).
3. وزن‌ها و آستانه‌های `config.yaml` (بخش‌های `confidence` و `filter`) و انتخاب نوع فیلتر فقط روی Validation تنظیم شوند.
4. خطا را **به تفکیک بازه فاصله** گزارش کنید.
5. روی دیتاست عمومی خوب‌بودن یعنی «ایده کار می‌کند»؛ دقت نهایی فقط روی دوربین و ویدئوی خودتان معتبر است.
6. نتیجه شبیه‌سازی (تست‌های خود پروژه) دقت واقعی نیست. مثلاً در شبیه‌سازی با نویز زیاد، EMA از Kalman پیش‌فرض بهتر درآمد؛ این فقط نشان می‌دهد انتخاب فیلتر باید روی داده واقعی انجام شود.

## ۶. عیب‌یابی

| پیام | علت و راه‌حل |
|---|---|
| `source ... is not recognized` | در ویندوز: `.venv\Scripts\Activate.ps1` (اگر ExecutionPolicy خطا داد: `Set-ExecutionPolicy -Scope Process Bypass`) |
| `Calibration file not found` | اول `src.calibration.approx` (تست سریع) یا `src.calibration.intrinsic` (واقعی) را اجرا کنید |
| `Frame is WxH but the camera was calibrated at ...` | رزولوشن ویدئو با رزولوشن کالیبراسیون فرق دارد؛ همان رزولوشن را به کار ببرید یا دوباره کالیبره کنید |
| `libGL` هنگام import (بیشتر در لینوکس) | `pip uninstall -y opencv-python` و بعد `pip install opencv-python-headless` (با نسخه headless پنجره `mark_markers` باز نمی‌شود) |
| `Not enough videos ... would be empty` | حداقل ۳ ویدئوی جدا لازم است |
| `Only N usable images, need >= 10` | تصاویر شطرنجی بیشتر یا واضح‌تر بگیرید |
| `No predictions for this track id` / `No usable predictions` | `--track-id` را از ویدئوی خروجی بخوانید |
| `Mark times must be strictly increasing` | در فایل marks دو سطر زمان یکسان دارند یا ترتیب زمانی رعایت نشده |
| `Not enough markers` | برای کالیبراسیون خارجی با ارتفاع ثابت حداقل ۲ نشانگر (و با `--fit-height` حداقل ۴) لازم است |
| اولین اجرای YOLO کند است | وزن‌ها دانلود می‌شوند؛ اینترنت لازم است |
| `Oracle mode needs an obj_id` | فایل gt بدون شناسه شیء است؛ آداپتور باید `obj_id` بدهد |
