import requests
import socket
import ipaddress
from urllib.parse import urlparse, urljoin

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; AIWebsiteSummarizer/1.0)"
}


def validate_url(url):
    url = url.strip()

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS websites are allowed.")

    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Please enter a valid public website URL.")

    if parsed.port and parsed.port not in (80, 443):
        raise ValueError("Only standard web ports are allowed.")

    try:
        addresses = socket.getaddrinfo(
            parsed.hostname, None, type=socket.SOCK_STREAM
        )
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if not ip.is_global:
                raise ValueError("Private or restricted addresses are not allowed.")
    except socket.gaierror:
        raise ValueError("Could not find that website.")

    return url


def fetch_website_contents(url):
    try:
        current_url = validate_url(url)

        for _ in range(6):
            response = requests.get(
                current_url,
                headers=HEADERS,
                timeout=15,
                allow_redirects=False
            )

            if response.is_redirect:
                next_url = response.headers.get("Location")
                if not next_url:
                    return "Error: Invalid website redirect."

                current_url = validate_url(
                    urljoin(current_url, next_url)
                )
                continue

            response.raise_for_status()
            break
        else:
            return "Error: Too many website redirects."

        from bs4 import BeautifulSoup

        soup = BeautifulSoup(response.text, "html.parser")
        title = soup.title.get_text(strip=True) if soup.title else "No title found"

        for tag in soup([
            "script", "style", "nav", "footer",
            "header", "img", "input"
        ]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)

        if not text:
            return "No readable webpage content found."

        return f"Title: {title}\n\nPage contents:\n{text[:20000]}"

    except (ValueError, requests.exceptions.RequestException) as error:
        return f"Could not fetch website: {error}"
