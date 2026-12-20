"""Geocode address rows with provider-specific batching and pacing."""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import suppress
from datetime import UTC
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import laceleaf
from laceleaf.offline import check_remote_url_offline, is_loopback_url

from .._common._registry import wrap_bound_tool

GEOCODE_KEYS = {"geocodio": "GEOCODIO_API_KEY", "mapbox": "MAPBOX_API_KEY", "here": "HERE_API_KEY",
         "google": "GOOGLE_MAPS_API_KEY", "opencage": "OPENCAGE_API_KEY"}
GEOCODE_PROVIDERS = (*GEOCODE_KEYS, "photon", "nominatim")
_URLS = {"geocodio": "https://api.geocod.io/v2.2/geocode", "mapbox": "https://api.mapbox.com/search/geocode/v6/batch"}
_BATCH = {"geocodio": 1000, "mapbox": 50}


def _transient(message, retry_after=None):
    error = ConnectionError(message)
    if retry_after is not None and not isinstance(retry_after, bool):
        try:
            parsed = float(retry_after)
        except (TypeError, ValueError, OverflowError):
            with suppress(ValueError, TypeError, OverflowError):
                when = parsedate_to_datetime(str(retry_after))
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                parsed = when.timestamp() - time.time()
                if math.isfinite(parsed):
                    error.retry_after = parsed
        else:
            if math.isfinite(parsed):
                error.retry_after = parsed
    return error


def _post(provider, addresses, key, options):
    url = _URLS[provider]
    headers = {"Content-Type": "application/json", "User-Agent": "laceleaf-geocode"}
    if provider == "geocodio":
        headers["Authorization"] = f"Bearer {key}"
        body = addresses
        query = {**options, "limit": 1}
    else:
        query = {"access_token": key, "permanent": "true"}
        body = [{**options, "q": address, "limit": 1} for address in addresses]
    req = Request(url + "?" + urlencode(query, doseq=True), json.dumps(body).encode(), headers)
    try:
        with urlopen(req, timeout=180) as response:
            data = json.load(response)
    except HTTPError as exc:
        message = f"{provider} HTTP {exc.code}"
        if exc.code in (408, 429) or 500 <= exc.code < 600:
            raise _transient(message, (exc.headers or {}).get("Retry-After")) from None
        if exc.code in (401, 402, 403):
            raise laceleaf.Stop(message) from None
        raise RuntimeError(message) from None
    except (OSError, IncompleteRead):
        raise ConnectionError(f"{provider} request failed") from None
    except ValueError:
        raise RuntimeError(f"{provider} request failed") from None
    items = data.get("results" if provider == "geocodio" else "batch")
    if not isinstance(items, list) or len(items) != len(addresses):
        raise RuntimeError(f"{provider} returned an incomplete batch")
    return items


def _single(provider, address, key, base_url, options):
    try:
        from geopy import geocoders
        from geopy.adapters import URLLibAdapter
        from geopy.exc import (
            GeocoderAuthenticationFailure,
            GeocoderInsufficientPrivileges,
            GeocoderQueryError,
            GeocoderQuotaExceeded,
            GeocoderRateLimited,
            GeocoderServiceError,
        )
    except ImportError:
        raise laceleaf.Stop("Install laceleaf[geocode] for this provider") from None
    cls = {"google": geocoders.GoogleV3, "opencage": geocoders.OpenCage, "here": geocoders.HereV7,
           "photon": geocoders.Photon, "nominatim": geocoders.Nominatim}[provider]
    url = urlsplit(base_url)
    kwargs = {"scheme": url.scheme, "domain": url.netloc} if base_url else {}
    try:
        with cls(*([key] if key else []), user_agent="laceleaf-geocode", timeout=15, adapter_factory=URLLibAdapter, **kwargs) as client:
            match = client.geocode(address, **options)
            return (match.latitude, match.longitude) if match else None
    except GeocoderRateLimited as exc:
        raise _transient(f"{provider} rate limited", exc.retry_after) from None
    except (GeocoderAuthenticationFailure, GeocoderInsufficientPrivileges, GeocoderQuotaExceeded) as exc:
        raise laceleaf.Stop(f"{provider}: {type(exc).__name__}") from None
    except GeocoderQueryError:
        raise ValueError(f"{provider} rejected query") from None
    except (GeocoderServiceError, OSError):
        raise ConnectionError(f"{provider} request failed") from None
    except Exception as exc:
        # Provider exceptions may contain a URL with the credential.
        raise RuntimeError(f"{provider}: {type(exc).__name__}") from None


def _coordinates(provider, item, address):
    if "error" in item:
        raise ValueError
    if provider == "geocodio":
        if item.get("query", address) != address:
            raise ValueError
        results = item["response"]["results"]
        if results == []:
            return None
        location = results[0]["location"]
        return location["lat"], location["lng"]
    if item["features"] == []:
        return None
    lon, lat = item["features"][0]["geometry"]["coordinates"]
    return lat, lon


def _result(unit, coords):
    if coords is None:
        return unit.result(point=None, geocode_status="not_found")
    lat, lon = map(float, coords)
    return unit.result(point=laceleaf.Point(lat, lon), geocode_status="ok")


@laceleaf.tool(name="geocode", columns={"point": laceleaf.Point, "geocode_status": str}, version=2,
            paid=lambda settings: settings.get("provider", "geocodio") in GEOCODE_KEYS,
            bindings={"geo": {"kind": "geo", "column": "point"}})
def _geocode(unit: laceleaf.Row | laceleaf.Batch, *, provider: str = "geocodio", field: str = "address",
             base_url: str = "", options: dict[str, Any] | None = None):
    rows = unit if isinstance(unit, laceleaf.Batch) else [unit]
    valid = [row for row in rows if row[field] is not None and str(row[field]).strip()]
    if not valid:
        return [_result(row, None) for row in rows]
    if not is_loopback_url(base_url):
        check_remote_url_offline(base_url or provider, op="geocode")
    key = os.getenv(GEOCODE_KEYS[provider]) if provider in GEOCODE_KEYS else None
    if provider in GEOCODE_KEYS and not key:
        raise laceleaf.Stop(f"Configure {GEOCODE_KEYS[provider]}")
    if provider not in _BATCH:
        if isinstance(unit, laceleaf.Batch):
            raise laceleaf.Stop("Use parallel= for single-address providers")
        return _result(unit, _single(provider, str(unit[field]).strip(), key, base_url, options or {}))
    addresses = [str(row[field]).strip() for row in valid]
    items = _post(provider, addresses, key, options or {})
    sent = {row.ref for row in valid}
    results = [_result(row, None) for row in rows if row.ref not in sent]
    for row, address, item in zip(valid, addresses, items, strict=True):
        try:
            results.append(_result(row, _coordinates(provider, item, address)))
        except (KeyError, IndexError, ValueError, TypeError, AttributeError, laceleaf.LaceleafError):
            results.append(row.failure(f"{provider} item failed"))
    return results


def _configure(settings):
    provider = settings.get("provider", "geocodio")
    if provider not in GEOCODE_PROVIDERS:
        raise ValueError("Unknown geocoding provider")
    base = settings.get("base_url")
    if base:
        url = urlsplit(base)
        if (provider in GEOCODE_KEYS or url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.path.strip("/") or url.query or url.fragment):
            raise ValueError("Use a Photon or Nominatim server origin")
    public = provider in ("photon", "nominatim") and (not base or urlsplit(base).hostname in
                                                       ("nominatim.openstreetmap.org", "photon.komoot.io"))
    batch = _BATCH.get(provider)
    # Mapbox counts each query towards the default 1,000/minute allowance.
    rate = 1 if public or provider == "opencage" else 1 / 3 if provider == "mapbox" else None
    return laceleaf.ConfiguredTool(fn=_geocode.fn, settings=settings, batch=batch,
                                parallel=1 if batch or public else 8, rate_limit=rate)


geocode = wrap_bound_tool(_geocode, _configure, name="geocode", doc=(
    "Transient requests retry twice with backoff. "
    "Geocode one address per row. Use field= to select the address column. Geocodio and Mapbox use "
    "batch POSTs. Mapbox uses permanent storage (requires an eligible account). Google, OpenCage, HERE, "
    "Photon and Nominatim use laceleaf[geocode]. Set provider keys through environment variables. "
    "Use a self-hosted base_url for bulk Photon/Nominatim runs."
))
