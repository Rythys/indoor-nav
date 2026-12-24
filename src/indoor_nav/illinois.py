"""Obtain the public dataset's temporary URL in a separate browser session."""

from urllib.parse import urlsplit

from .archive import DEFAULT_URL

PAGE = "https://databank.illinois.edu/datasets/IDB-0228701"


def robot_url():
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError:
        raise OSError("Install the browser extra with pip install -e '.[browser]'") from None

    try:
        with sync_playwright() as pw:
            for channel in ("chrome", "msedge", None):
                try:
                    browser = pw.chromium.launch(channel=channel, headless=False)
                    break
                except Error:
                    continue
            else:
                raise OSError("Install Chrome, Edge or run playwright install chromium")
            try:
                # Reject the full download. Only the URL is needed for Range requests.
                page = browser.new_page(accept_downloads=False)
                page.goto(PAGE, wait_until="domcontentloaded", timeout=60000)
                link = page.locator(
                    f'a[href="{urlsplit(DEFAULT_URL).path}"], a[href="{DEFAULT_URL}"]'
                )
                with page.expect_download(timeout=90000) as event:
                    link.first.click(timeout=60000)
                url = event.value.url
            finally:
                browser.close()
    except Error:
        raise OSError(
            "Illinois did not return a download. Use --source - with a fresh S3 link."
        ) from None
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "medusa-main.s3.us-east-2.amazonaws.com"
        or not parsed.path.endswith("/Robot_Dataset.zip")
    ):
        raise OSError("Unexpected download destination. Use --source - with a fresh S3 link.")
    return url
