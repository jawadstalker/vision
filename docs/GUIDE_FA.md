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
| سرعت (FPS و تأخیر)، آزمون شرایط ناپایدار، جبران لرزش، تنظیم خودکار اطمینان | آماده و تست‌شده روی شبیه‌سازی؛ **روی سخت‌افزار و ویدئوی واقعی شما اجرا نشده** |
| دیتاست عمومی (TruckDrive) | آداپتور نوشته شد و روی داده ساختگی با همان ساختار تست شد؛ **روی فایل‌های واقعی هنوز اجرا نشده** |
| دقت واقعی روی دوربین شما | هنوز اندازه‌گیری نشده |

## ۱. نصب و بررسی سلامت

```powershell
pip install -r requirements.txt
python -m pytest -q
```
باید همه تست‌ها پاس شوند (الان ۱۰۲ تست). اگر تستی افتاد، خروجی را بفرستید.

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
- **اگر این دستور (`src.calibration.approx`) هیچ چیزی چاپ نکرد و فایل نساخت:** نسخه قبلی یک باگ داشت (بدون اجرا و بدون پیام). پچ ۷ را نصب کنید؛ اصلاح شده و تست خودکار دارد.

## ۳. مسیر B: ارزیابی روی TruckDrive (ساختار تأییدشده روی `scene_28_1`)

مجوز **غیرتجاری** است (استفاده شخصی و آموزشی مجاز؛ مدل‌های آموزش‌دیده روی آن هم همین محدودیت را دارند). اگر پروژه برای کارفرمای تجاری است، قبل از استفاده بررسی کنید یا از `licensing@torc.ai` تأیید کتبی بگیرید.

**۱. آماده‌سازی:** در Hugging Face وارد شوید، مجوز دیتاست `Torc-Robotics/TruckDrive` را بپذیرید و توکن بسازید.
```powershell
pip install -U huggingface_hub
hf auth login
```

**۲. حجم یک صحنه را ببینید** (چیزی دانلود نمی‌شود):
```powershell
python -m src.cli.hf_scene_size --path TruckDrive --shallow --match scene_28
python -m src.cli.hf_scene_size --path TruckDrive/scene_28_1
```
برای `scene_28_1` کل صحنه ۱۰٫۲ گیگابایت است (لیدار ۴٫۲، دوربین ۳٫۶، عمق ۲٫۲، رادار ۰٫۱۵). فقط دوربین و برچسب‌ها و کالیبراسیون لازم است (حدود ۳٫۶ گیگابایت).

**۳. دانلود:**
```powershell
hf download Torc-Robotics/TruckDrive download_truckdrive.py --repo-type dataset --local-dir D:\TruckDrive_tools
python D:\TruckDrive_tools\download_truckdrive.py --repo-id Torc-Robotics/TruckDrive --output-dir D:\TruckDrive --scene-ids scene_28_1 --camera --calibration --annotations --poses --unzip --remove-zips-after-unzip
```
(بدون `--repo-id` نسخه Hugging Face اسکریپت آدرس مخزن را با `/` اضافه می‌فرستد و خطا می‌دهد. `--all-modalities` و `--all-scenes` نزنید.) صحنه در `D:\TruckDrive\TruckDrive\scene_28_1` قرار می‌گیرد.

**۳-ب. دانلود با قابلیت ادامه** (اگر برق/اینترنت قطع می‌شود): نسخه‌های جدید `huggingface_hub` بعد از قطع‌شدن، دانلود فایل بزرگ را از صفر شروع می‌کنند. دستور زیر فایل نیمه‌کاره را به‌صورت `*.zip.part` نگه می‌دارد و دفعه بعد فقط ادامه را می‌گیرد (با درخواست `Range`) و بعد همان‌طور که اسکریپت رسمی عمل می‌کند استخراجش می‌کند:
```powershell
python -m src.cli.download_scene --scene scene_21_23 --scene scene_12_38 --scene scene_3_66 --output-dir D:\TruckDrive
```
- هر وقت قطع شد، **همان دستور را دوباره بزنید**. صحنه‌هایی که کامل استخراج شده‌اند رد می‌شوند.
- ورود با `hf auth login` لازم است. این دستور روی سرور واقعی Hugging Face دانلود و استخراج کرد (`scene_12_38`) و یک خطای موقت SSL را خودش دوباره امتحان کرد. ولی **ادامه‌دادن بعد از قطع کامل** (قطع وسط دانلود و ادامه با `Range`) هنوز روی سرور واقعی دیده نشده است. اگر در خروجی دیدید `server ignored the Range header`، یعنی آن‌جا ادامه‌دادن پشتیبانی نمی‌شود.
- لپ‌تاپ را به برق بزنید و خواب (Sleep) را در حین دانلود خاموش کنید: `powercfg /change standby-timeout-ac 0`.
- فایل‌های نیمه‌کاره اسکریپت رسمی مثلاً در `D:\TruckDrive\.cache` می‌مانند؛ بعد از دانلود موفق می‌توانید پوشه `.cache` را پاک کنید تا فضا آزاد شود.

**۴. بازرسی:**
```powershell
python -m src.cli.inspect_scene --scene D:\TruckDrive\TruckDrive\scene_28_1
python -m src.cli.inspect_details --scene D:\TruckDrive\TruckDrive\scene_28_1
```

**۵. تبدیل به قالب پروژه:**
```powershell
python -m src.cli.adapt_truckdrive --scene D:\TruckDrive\TruckDrive\scene_28_1 --out data\samples.jsonl
```
- هر دوربین یک «ویدئو» می‌شود (`scene_28_1__forward_left_narrow` و غیره). به‌طور پیش‌فرض دو دوربین باریک (۳۰ درجه) و دوربین میانی (۶۰ درجه) استفاده می‌شوند؛ دوربین‌های واید مدل اعوجاج `equidistant` دارند و ردشان می‌کنم.
- از جعبه ۲دی خود دیتاست و فاصله مستقیم دوربین تا مرکز جعبه ۳دی استفاده می‌شود. خط **`[check] ... OK`** در خروجی بررسی می‌کند فاصله‌ها و جعبه‌ها با هم می‌خوانند. اگر `FAILED` چاپ شد، به فاصله‌ها اعتماد نکنید و خروجی را بفرستید.
- فقط کلاس‌های `Vehicle-Passenger` و `Vehicle` با ارتفاع ۱٫۱ تا ۲٫۲ متر نگه داشته می‌شوند (کامیون‌ها کنار گذاشته می‌شوند).

**۶. ارزیابی:**
```powershell
python -m src.cli.export_samples --samples data\samples.jsonl --class car=0 --max-range 500 --no-copy-images
python -m src.cli.run_samples --samples data\samples.jsonl --mode oracle --bbox-noise-px 1.0 --target-height 1.5
python -m src.cli.evaluate_dataset --gt data\gt --pred outputs\preds --bands 0-100,100-200,200-300,300-400,400-500
python -m src.cli.compare_filters --gt data\gt --pred outputs\preds
```
- `--target-height 1.5` ارتفاع تقریبی خودروی سواری است. ارتفاع واقعی خودروها متفاوت است، پس مقداری سوگیری از خود این فرض می‌آید (ستون `height_m` در فایل‌های `data\gt` ارتفاع واقعی هر شیء را دارد).
- حالت `oracle` از جعبه‌های واقعی دیتاست استفاده می‌کند و فقط **بخش فاصله‌یابی** را می‌سنجد. `--drop-prob 0.3` از دست رفتن ۳۰٪ تشخیص‌ها را شبیه‌سازی می‌کند.
- حالت `--mode yolo --weights ...` همین کار را با تشخیص‌دهنده واقعی می‌کند (برای آن تصاویر لازم‌اند: `--no-copy-images` را برندارید و دستور `export_samples` بدون آن اجرا شود).

**۷. تشخیص منشأ خطا** (وقتی خطاها بزرگ یا عجیب‌اند):
```powershell
python -m src.cli.adapt_truckdrive --scene D:\TruckDrive\TruckDrive\scene_28_1 --out data\samples.jsonl
python -m src.cli.export_samples --samples data\samples.jsonl --class car=0 --max-range 500 --no-copy-images
python -m src.cli.run_samples --samples data\samples.jsonl --mode oracle --bbox-noise-px 1.0 --target-height 1.5
python -m src.cli.diagnose_errors --gt data\gt --pred outputs\preds --samples data\samples.jsonl --assumed-height 1.5
```
گزارش خطا را به تفکیک این‌ها می‌دهد: فاصله، سرعت نزدیک‌شدن شیء، `truncation` و `occlusion` (بریده‌شدن و پوشیدگی)، درصد فریم‌هایی که فیلتر اندازه‌گیری را رد کرده (`held%`)، و بدترین ده شیء. جدول «ارتفاع واقعی در برابر ارتفاع فرضی» هم خطای ناشی از گشادبودن جعبه ۲دی را از خطای ناشی از فرض یک ارتفاع برای همه خودروها جدا می‌کند. دو دستور اول را حتماً دوباره اجرا کنید، چون ستون‌های `truncation` و `occlusion` در نسخه قبلی نبودند.

**۸. ارزیابی در بازه پروژه و با ارتفاع معلوم هدف** (نزدیک‌ترین حالت به کاربرد واقعی: یک مدل خودرو با ارتفاع مشخص):
```powershell
python -m src.cli.export_samples --samples data\samples.jsonl --class car=0 --min-range 50 --max-range 500 --no-copy-images
python -m src.cli.run_samples --samples data\samples.jsonl --mode oracle --bbox-noise-px 1.0 --object-heights
python -m src.cli.evaluate_dataset --gt data\gt --pred outputs\preds --bands 50-100,100-200,200-300,300-400,400-500
```
- `--min-range 50` اشیای نزدیک‌تر از ۵۰ متر را حذف می‌کند (بازه سند ۵۰ تا ۵۰۰ است). در دیتاست رانندگی، اشیای خیلی نزدیک کنار کامیون هستند و جعبه‌شان اغلب از پایین تصویر بریده است.
- `--object-heights` به هر شیء ارتفاع **واقعی** خودش را می‌دهد (به‌جای یک ارتفاع فرضی برای همه). اگر هدف یک مدل خودروی مشخص با ارتفاع معلوم باشد (مثل پژو ۲۰۶، ۱٫۴۳ متر)، همین حالت مناسب‌تر است. بدون آن، اختلاف ارتفاع واقعی خودروها با عدد فرضی (مثلاً SUV‌ها حدود ۱٫۷ متر) خطای سیستماتیک می‌سازد.
- جعبه‌ای که از **بالا یا پایین تصویر** بریده شده باشد دیگر فاصله نمی‌دهد (ارتفاعش نامعتبر است). جعبه‌ای که از چپ یا راست بریده شده وزن کمتر می‌گیرد.

**۹. پیدا کردن صحنه‌های دارای ماشین در ۳۰۰ تا ۵۰۰ متر** (پیش از دانلود تصویرها):
```powershell
python -m src.cli.scan_truckdrive --limit 60 --seed 0
```
- برای هر صحنه فقط `annotations.zip` (حدود ۴ تا ۵ مگابایت) دانلود می‌شود؛ ۶۰ صحنه حدود ۲۷۰ مگابایت.
- صحنه‌ها را بر اساس تعداد ماشین‌هایی که یکی از دو دوربین باریک در ۳۰۰ تا ۵۰۰ متر می‌بیند رتبه می‌دهد، جدول را در `outputs\scene_scan.csv` ذخیره می‌کند و در پایان دستور دانلود بهترین‌ها را چاپ می‌کند (`--scene-ids` یک رشته با فاصله است، مثل `"scene_a scene_b"`).
- هر صحنه حدود ۳٫۶ گیگابایت است (فقط دوربین و برچسب‌ها). روی SSD ۲۳۸ گیگابایتی شما چند صحنه کافی است.
- نتیجه اسکن ۶۰ صحنه تصادفی: ۱۰ صحنه فایل `annotations.zip` نداشت (۴۰۴) و در ۵۰ صحنه دیگر تقریباً هیچ خودرویی در ۴۰۰ تا ۵۰۰ متر نبود (فقط یک نمونه). بهترین‌ها برای ۳۰۰ تا ۴۰۰ متر: `scene_3_66` (فقط ۵۵ فریم)، `scene_12_38` و `scene_21_23`. پس بازه ۴۰۰ تا ۵۰۰ متر را با TruckDrive نمی‌توان سنجید و ضبط ویدئوی خودتان لازم است. حجم واقعی دوربین (اندازه‌گیری‌شده): `scene_3_66` حدود ۳٫۵۷ گیگابایت، `scene_12_38` حدود ۲٫۷۴ و `scene_21_23` حدود ۲٫۰۳ گیگابایت. حجم دوربین به تعداد فریم‌های دارای برچسب وابسته نیست، پس هر صحنه ۲ تا ۴ گیگابایت است. با سرعت حدود ۱ مگابایت بر ثانیه‌ای که قبلاً دیدید، هر ۳٫۶ گیگابایت حدود ۱ ساعت و ۲۰ دقیقه طول می‌کشد.

**۱۰. اجرای YOLO واقعی روی این داده** (GPU شما MX150 با ۲ گیگابایت حافظه است، پس محدودیت جدی دارد):
```powershell
python -m src.cli.run_samples --samples data\samples.jsonl --mode yolo --weights yolov8n.pt --target-height 1.7
python -m src.cli.evaluate_dataset --gt data\gt --pred outputs\preds --bands 50-100,100-200,200-300,300-400,400-500
```
- تصویرها ۳۸۴۸×۲۱۶۸ هستند و `imgsz: 1280` در `config.yaml` آن‌ها را حدود ۳ برابر کوچک می‌کند. در دوربین باریک، خودرویی در ۵۰۰ متری حدود ۲۱ پیکسل ارتفاع دارد و بعد از کوچک‌کردن حدود ۷ پیکسل می‌شود؛ تشخیص روی بردهای دور ضعیف خواهد بود (recall کم).
- با ۲ گیگابایت حافظه GPU، `imgsz` بزرگ (۲۵۶۰ یا ۳۸۴۰) جا نمی‌شود. گزینه‌ها: اجرا روی CPU (کند)، بریدن ناحیه اطراف افق در رزولوشن اصلی، یا GPU ابری (Colab یا Kaggle). آموزش YOLO روی ۲ گیگابایت با رزولوشن بالا عملاً ممکن نیست و باید روی GPU ابری انجام شود.
- `--target-height 1.7` تقریبی است (میانه ارتفاع خودروهای این صحنه حدود ۱٫۶۵ تا ۱٫۷۳ متر بود). تشخیص‌دهنده ارتفاع هر خودرو را نمی‌داند.

**خواندن گزارش `evaluate_dataset`:**
- `recall`: چند درصد ماشین‌های واقعی پیدا شدند (در بردهای دور معمولاً افت می‌کند).
- `MAPE`: میانگین خطای نسبی فاصله؛ **به تفکیک بازه** نگاه کنید.
- `filtered` در برابر `raw fused`: اثر فیلتر زمانی.
- `Spearman` اطمینان: باید مثبت و واضح باشد.
- `false positives` شامل ماشین‌هایی است که دیتاست برچسب نزده؛ همه‌اش خطای مدل نیست.

**محدودیت‌ها:**
- خودرو در حال حرکت است (حدود ۱۰۰ کیلومتر بر ساعت) و جاده صاف نیست؛ پس روش سطح زمین روی این داده خاموش است.
- یک صحنه فقط ۲۰ ثانیه است: برای نتیجه‌گیری و آموزش به چند صحنه نیاز دارید. دوربین‌های **یک صحنه** با هم در یک بخش (Train/Val/Test) می‌مانند (`make_dataset` بر اساس پیشوند `<صحنه>__` تقسیم می‌کند)، و حداقل ۳ صحنه لازم است.
- جعبه ۲دی دیتاست جعبه تشخیص‌دهنده نیست؛ ابتدا ببینید در چه شرایطی (`occluded` و غیره) کم‌کیفیت است (کلیدهای جعبه را `adapt_truckdrive` چاپ می‌کند).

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

### ۴-۷. سرعت، شرایط ناپایدار، جبران لرزش و تنظیم اطمینان

**سرعت** (معیار سند: حداقل ۵ فریم بر ثانیه و تأخیر کمتر از ۲ ثانیه):
```powershell
python -m src.cli.benchmark --video data\test1.mp4 --weights best.pt --max-frames 200
python -m src.cli.benchmark --video data\test1.mp4 --no-detector
```
- تأخیر = زمان پردازش **یک فریم** (تشخیص + رهگیری + فاصله) بدون خواندن ویدئو و بدون ترسیم. ۱۰ فریم اول (گرم‌شدن مدل) حذف می‌شود.
- `--no-detector` فقط ماژول فاصله را می‌سنجد. در محیط آزمایشی من حدود ۰٫۴ میلی‌ثانیه بود؛ زمان واقعی را تشخیص‌دهنده تعیین می‌کند و باید روی GPU/CPU خودتان اندازه بگیرید. با `--stabilize` هزینه جبران لرزش هم دیده می‌شود.

**جبران لرزش** (فقط دوربین ثابت؛ روی دوربین متحرک خودرو استفاده نشود):
```powershell
python -m src.cli.save_frame --video data\static.mp4 --time 2.0 --out data\ref.png
python -m src.cli.run_demo --video data\test1.mp4 --stabilize-ref data\ref.png
```
- `ref.png` باید همان فریمی باشد که کالیبراسیون خارجی (`mark_markers`) را روی آن انجام دادید، یا یک فریم بدون لرزش با همان میدان دید. بدون `--stabilize-ref` فریم اول ویدئو مرجع می‌شود و اگر آن فریم لرزیده باشد، همان خطا ثابت می‌ماند.
- ماشین‌ها از برآورد لرزش کنار گذاشته می‌شوند. پس‌زمینه باید بافت داشته باشد؛ روی آسمان یا دیوار صاف برآورد نامطمئن است و مقدار قبلی نگه داشته می‌شود.

**آزمون شرایط ناپایدار** (مقایسه شرایط مرجع با نور، تاری، نویز، فشرده‌سازی، وضوح پایین و لرزش):
```powershell
python -m src.cli.robustness --video data\test1.mp4 --gt data\gt_test1.csv --weights best.pt
python -m src.cli.robustness --video data\test1.mp4 --gt data\gt_test1.csv --conditions ref,blur:2,blur:4,shake:2,shake:4 --stabilize-ref data\ref.png
```
- شرط‌های پیش‌فرض: `ref, dark:0.5, bright:1.6, gamma:0.6, blur:3, noise:12, jpeg:20, lowres:0.5, shake:3` و شدت هر کدام قابل تغییر است.
- برای هر شرط MAPE، درصد نمونه‌های معتبر و میانگین اطمینان جدا گزارش می‌شود. انتظار: هرجا خطا بالا می‌رود، اطمینان پایین بیاید.
- شدت هر اختلال را در گزارش فنی ثبت کنید. مه غلیظ، باران شدید و پوشیدگی کامل خودرو طبق سند خارج از محدوده تضمین‌اند و باید به‌عنوان محدودیت ذکر شوند.

**تنظیم اطمینان** (**فقط روی ویدئوهای Validation**):
```powershell
python -m src.cli.tune_confidence --gt data\gt --pred outputs\preds
python -m src.cli.tune_confidence --single data\gt_a.csv outputs\pred_a.csv 1 --single data\gt_b.csv outputs\pred_b.csv 1 --single data\gt_c.csv outputs\pred_c.csv 1
```
- پیش‌بینی‌ها باید با همین نسخه ساخته شده باشند (ستون‌های `f_*` دارند)؛ فایل‌های قدیمی را دوباره بسازید.
- حداقل ۳ ویدئو لازم است تا اعتبارسنجی متقاطع (کنار گذاشتن یک ویدئو) انجام شود. فقط وقتی `ADOPT` چاپ شد وزن‌های پیشنهادی (`outputs\confidence_tuned.yaml`) را زیر `confidence:` در `config.yaml` کپی کنید. ابزار خودش فایل شما را تغییر نمی‌دهد.
- بعد از قفل‌شدن وزن‌ها دیگر به آن‌ها دست نزنید و فقط یک بار روی Test گزارش بگیرید.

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
| `Predictions have no factor columns` | پیش‌بینی‌ها با نسخه قدیمی ساخته شده‌اند؛ `run_demo` یا `run_samples` را دوباره اجرا کنید |
| `Reference image is WxH, calibration is ...` | تصویر مرجع جبران لرزش با رزولوشن کالیبراسیون یکی نیست |
| اولین اجرای YOLO کند است | وزن‌ها دانلود می‌شوند؛ اینترنت لازم است |
| `[SKIPPED] scene_...: missing ...` یا `Scene folder not found` | دانلود آن صحنه کامل نشده یا مسیر غلط است. با `dir D:\TruckDrive\TruckDrive\scene_X` ببینید پوشه‌های `camera`، `calibrations` و `annotations` وجود دارند. **خروجی ارزیابی بعد از این پیام فقط شامل صحنه‌هایی است که پردازش شدند** |
| `Oracle mode needs an obj_id` | فایل gt بدون شناسه شیء است؛ آداپتور باید `obj_id` بدهد |
