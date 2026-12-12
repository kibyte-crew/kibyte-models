"""Public-domain NASA photos, used only to check the converted models. Not committed."""
import json
import os
import urllib.parse
import urllib.request


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "sample-fetcher/1.0"})
    return urllib.request.urlopen(request, timeout=60).read()


os.makedirs("samples", exist_ok=True)
count = 0
for query in ["astronaut official portrait", "space station crew portrait"]:
    found = json.loads(get("https://images-api.nasa.gov/search?media_type=image&q=" + urllib.parse.quote(query)))
    taken = 0
    for item in found["collection"]["items"]:
        if taken >= 10:
            break
        links = [link["href"] for link in item.get("links", [])]
        medium = [u for u in links if "~medium.jpg" in u] or [u for u in links if u.endswith(".jpg")]
        if not medium:
            continue
        try:
            data = get(medium[0].replace(" ", "%20"))
        except OSError:
            continue
        with open("samples/s%02d.jpg" % count, "wb") as out:
            out.write(data)
        count += 1
        taken += 1
print(count, "samples")
