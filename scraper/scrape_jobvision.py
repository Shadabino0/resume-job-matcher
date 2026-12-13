import re
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

# ======================= تنظیمات =======================
# آدرس لیست آگهی‌ها (اگه آدرس جستجو/فیلتر دارید اینجا بذارید)
LIST_URL = "https://jobvision.ir/jobs/category/data-science"
TARGET_NEW = 150          # تعداد آگهی «مرتبط و جدید» که می‌خواید
MAX_PAGES = 200           # حداکثر تعداد صفحه‌ی لیست برای بررسی (ایمنی)
MAX_CHECKED = 1500        # حداکثر تعداد آگهی که بررسی می‌شه (ایمنی)
LINK_PATTERN = r"/jobs/\d+"   # الگوی لینک یک آگهی
OUTPUT_DIR = Path("ads")      # پوشه‌ی خروجی (فایل‌های قبلی دست نمی‌خورن)
# لینک آگهی‌های نامرتبط (تا دوباره بررسی نشن)
CHECKED_FILE = Path("checked_links.txt")
DELAY = 3                 # ثانیه مکث بین درخواست‌ها
HEADLESS = True           # False = پنجره‌ی مرورگر دیده بشه
# حداقل تعداد کلمه‌ی کلیدی متفاوت در متن (اگه در عنوان نبود)
MIN_BODY_HITS = 3

# اگه یکی از این‌ها در «عنوان» آگهی باشه، آگهی مرتبط حساب می‌شه
TITLE_KEYWORDS = [
    "هوش مصنوعی", "یادگیری ماشین", "یادگیری عمیق", "علم داده", "دیتا", "داده",
    "پایتون", "برنامه نویس", "نرم افزار", "توسعه دهنده", "کامپیوتر", "ماشین لرنینگ",
    "nlp", "ai", "machine learning", "deep learning", "python", "developer",
    "software", "data", "backend", "frontend", "full stack", "devops", "llm",
]

# در «متن» آگهی شمرده می‌شن؛ اگه حداقل MIN_BODY_HITS تای متفاوت باشن، مرتبط حساب می‌شه
BODY_KEYWORDS = [
    "هوش مصنوعی", "یادگیری ماشین", "یادگیری عمیق", "پایتون", "python",
    "machine learning", "deep learning", "nlp", "tensorflow", "pytorch", "llm",
    "sql", "docker", "git", "api", "react", "django", "نرم افزار", "برنامه نویس",
]
# =======================================================

OUTPUT_DIR.mkdir(exist_ok=True)


def normalize(text):
    """یکدست‌سازی حروف و نیم‌فاصله برای مقایسه‌ی کلمات کلیدی."""
    text = text.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    return text.lower()


def has_keyword(text, keyword):
    keyword = normalize(keyword)
    if keyword.isascii():
        return re.search(r"\b" + re.escape(keyword) + r"\b", text) is not None
    return keyword in text


def is_relevant(title, body):
    t = normalize(title)
    b = normalize(body)
    if any(has_keyword(t, k) for k in TITLE_KEYWORDS):
        return True
    hits = sum(1 for k in BODY_KEYWORDS if has_keyword(b, k))
    return hits >= MIN_BODY_HITS


def load_existing():
    """لینک و آخرین شماره‌ی آگهی‌های قبلی را از پوشه‌ی ads می‌خواند."""
    existing_links = set()
    last_num = 0
    for f in OUTPUT_DIR.glob("ad_*.txt"):
        try:
            num = int(f.stem.split("_")[1])
            last_num = max(last_num, num)
            first_line = f.read_text(
                encoding="utf-8").split("\n", 1)[0].strip()
            existing_links.add(first_line.split("?")[0])
        except Exception:
            pass
    return existing_links, last_num


def load_checked():
    if CHECKED_FILE.exists():
        lines = CHECKED_FILE.read_text(encoding="utf-8").splitlines()
        return {l.strip() for l in lines if l.strip()}
    return set()


def get_page_links(page, page_num):
    """لینک آگهی‌های یک صفحه‌ی لیست را برمی‌گرداند."""
    sep = "&" if "?" in LIST_URL else "?"
    url = f"{LIST_URL}{sep}page={page_num}"
    print(f"\nدر حال خواندن لیست، صفحه {page_num} ...")
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(4000)

    for _ in range(6):   # اسکرول برای لود شدن آگهی‌های تنبل (lazy)
        page.mouse.wheel(0, 3000)
        time.sleep(1)

    hrefs = page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
    links, seen = [], set()
    for h in hrefs:
        if re.search(LINK_PATTERN, h):
            clean = h.split("?")[0]
            if clean not in seen:
                seen.add(clean)
                links.append(clean)
    return links


def get_title(page):
    el = page.query_selector("h1")
    if el:
        t = el.inner_text().strip()
        if t:
            return t
    return page.title()


def extract_text(page):
    """متن اصلی آگهی را برمی‌گرداند."""
    for selector in ["main", "article", "body"]:
        el = page.query_selector(selector)
        if el:
            text = el.inner_text().strip()
            if len(text) > 200:
                return text
    return page.inner_text("body").strip()


def main():
    existing_links, last_num = load_existing()
    checked = load_checked()
    seen = existing_links | checked
    print(f"{len(existing_links)} آگهی قبلی و {len(checked)} آگهی ردشده پیدا شد.")
    print(f"آگهی‌های جدید از ad_{last_num + 1:03d} شروع می‌شن.")

    counter = last_num
    saved = 0
    checked_count = 0
    list_fail = 0
    page_num = 1
    known_list_links = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=HEADLESS)
        context = browser.new_context(locale="fa-IR")
        list_page = context.new_page()   # صفحه‌ی لیست
        ad_page = context.new_page()     # صفحه‌ی آگهی (جدا، تا لیست به‌هم نریزه)

        try:
            while saved < TARGET_NEW and page_num <= MAX_PAGES and checked_count < MAX_CHECKED:
                try:
                    links = get_page_links(list_page, page_num)
                    list_fail = 0
                except Exception as e:
                    list_fail += 1
                    print("  خطا در خواندن لیست:", e)
                    if list_fail >= 5:
                        print("چند بار پشت سر هم خطا داد؛ توقف.")
                        break
                    print("  ۳۰ ثانیه صبر و تلاش دوباره برای همین صفحه...")
                    time.sleep(30)
                    continue   # page_num عوض نمی‌شه

                if not links:
                    print("آگهی‌ای در این صفحه نبود؛ لیست تمام شد.")
                    break
                if all(l in known_list_links for l in links):
                    print("این صفحه تکراری بود؛ لیست تمام شد.")
                    break
                known_list_links.update(links)

                new_links = [l for l in links if l not in seen]
                print(
                    f"  {len(links)} لینک در صفحه، {len(new_links)} تای آن جدید است.")

                for url in new_links:
                    if saved >= TARGET_NEW or checked_count >= MAX_CHECKED:
                        break
                    checked_count += 1
                    print(
                        f"[بررسی {checked_count} | ذخیره‌شده {saved}/{TARGET_NEW}] {url}")
                    try:
                        ad_page.goto(
                            url, wait_until="domcontentloaded", timeout=60000)
                        ad_page.wait_for_timeout(4000)
                        title = get_title(ad_page)
                        text = extract_text(ad_page)
                    except Exception as e:
                        print("  خطا:", e)
                        time.sleep(DELAY)
                        continue   # ثبت نمی‌شه تا دفعه‌ی بعد دوباره امتحان بشه

                    seen.add(url)
                    if is_relevant(title, text):
                        counter += 1
                        saved += 1
                        filename = OUTPUT_DIR / f"ad_{counter:03d}.txt"
                        filename.write_text(
                            f"{url}\n\n{text}", encoding="utf-8")
                        print(f"  ✓ ذخیره شد: {filename.name} | {title}")
                    else:
                        with CHECKED_FILE.open("a", encoding="utf-8") as f:
                            f.write(url + "\n")
                        print(f"  ✗ نامرتبط، رد شد | {title}")
                    time.sleep(DELAY)

                page_num += 1
                time.sleep(DELAY)
        except KeyboardInterrupt:
            print("\nبا Ctrl+C متوقف شد. فایل‌های ذخیره‌شده سر جاشون هستن.")
        finally:
            browser.close()

    print(
        f"\nتمام شد! {saved} آگهی جدید ذخیره شد، {checked_count} آگهی بررسی شد.")
    if saved < TARGET_NEW:
        print("به هدف نرسید. LIST_URL رو روی آدرس جستجوی «هوش مصنوعی» بذارید و دوباره اجرا کنید؛")
        print("آگهی‌های قبلی و ردشده دوباره گرفته نمی‌شن.")


if __name__ == "__main__":
    main()
