"""
VerseDB information source for ComicTagger

VerseDB (https://versedb.com) is a comic book database with a REST API. This
talker maps its public `/api` surface onto ComicTagger's metadata types.
"""

# Copyright 2026 Reggio Digital
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import time
from typing import Any, Callable, cast

import settngs
from comicapi import utils
from comicapi.genericmetadata import ComicSeries, GenericMetadata, ImageHash, MetadataOrigin
from comicapi.issuestring import IssueString
from comicapi.utils import LocationParseError, parse_url
from comictalker import talker_utils
from comictalker.comiccacher import ComicCacher
from comictalker.comiccacher import Issue as CCIssue
from comictalker.comiccacher import Series as CCSeries
from comictalker.comictalker import ComicTalker, RLCallBack, TalkerDataError, TalkerError, TalkerNetworkError

try:
    import niquests as requests
except ImportError:
    import requests

logger = logging.getLogger(f"comictalker.{__name__}")

# Media that read right-to-left, used to set the CIX "Manga" flag
RTL_MEDIUMS = {"manga"}
# Media that are still manga-family (left-to-right)
MANGA_FAMILY_MEDIUMS = {"manhwa", "manhua"}

# ComicInfo AgeRating values by minimum age, highest first
AGE_RATINGS = ((18, "R18+"), (17, "Mature 17+"), (15, "MA15+"), (12, "Teen"))

# Search/issue list paging: stay well under the free hourly request cap
MAX_SEARCH_PAGES = 5
SERIES_PAGE_LIMIT = 50
ISSUE_PAGE_LIMIT = 100

MAX_TRIES = 3


class VerseDBTalker(ComicTalker):
    name: str = "VerseDB"
    id: str = "versedb"
    comictagger_min_ver: str = "1.6.0b7"
    website: str = "https://versedb.com"
    logo_url: str = f"{website}/images/logos/VerseDB-logo-square-1000x1000.png"
    token_url: str = f"{website}/my/apps/custom"
    attribution: str = f"Metadata provided by <a href='{website}'>{name}</a>"
    about: str = (
        f"<a href='{website}'>{name}</a> is a comic book database covering comics, manga, manhwa, "
        f"manhua, bande dessinée and magazines, with a REST API for cataloguing and discovery."
        f"<p>NOTE: A free <a href='{website}'>{name}</a> account and a personal API token "
        f"(scope <code>read:public</code>) are required. Generate one on your "
        f"<a href='{token_url}'>VerseDB apps page</a> and paste it "
        f"into the API Key field below. The free tier allows 300 requests/hour and 4,000/day; a Pro "
        f"subscription raises this to 1,000/hour and 20,000/day.</p>"
    )

    def __init__(self, version: str, cache_folder: pathlib.Path) -> None:
        super().__init__(version, cache_folder)
        # Default settings
        self.default_api_url = self.api_url = f"{self.website}/api/v1/"
        self.default_api_key = self.api_key = ""
        self.use_series_start_as_volume: bool = False
        self.fetch_variant_covers: bool = False
        # Polite spacing between requests; the server enforces the real hourly cap
        self.min_request_interval: float = 0.2
        self._last_request_ts: float = 0.0

    def register_settings(self, parser: settngs.Manager) -> None:
        parser.add_setting(
            "--versedb-use-series-start-as-volume",
            default=False,
            action=argparse.BooleanOptionalAction,
            display_name="Use series start as volume",
            help="Use the series start year as the volume number",
        )
        parser.add_setting(
            "--versedb-fetch-variant-covers",
            default=False,
            action=argparse.BooleanOptionalAction,
            display_name="Fetch variant covers",
            help="Fetch alternate variant covers to aid cover matching "
            "(one extra request per issue that has variants)",
        )
        parser.add_setting(
            f"--{self.id}-key",
            default="",
            display_name="API Key",
            help="Use the given VerseDB API token (scope read:public)",
        )
        parser.add_setting(
            f"--{self.id}-url",
            display_name="API URL",
            help=f"Use the given VerseDB API URL (default: {self.default_api_url})",
        )

    def parse_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        settings = super().parse_settings(settings)
        self.use_series_start_as_volume = settings["versedb_use_series_start_as_volume"]
        self.fetch_variant_covers = settings["versedb_fetch_variant_covers"]
        return settings

    def check_status(self, settings: dict[str, Any]) -> tuple[str, bool]:
        try:
            url = talker_utils.fix_url(settings[f"{self.id}_url"]) or self.default_api_url
            key = settings[f"{self.id}_key"] or self.default_api_key
            if not key:
                return f"An API token is required. Create one at {self.token_url}.", False
            resp = requests.get(
                url.rstrip("/") + "/series",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                    "user-agent": "comictagger/" + self.version,
                },
                params={"limit": 1},
                timeout=15,
            )
            if resp.status_code in (401, 403):
                return "Access denied. Invalid API token or missing read:public scope.", False
            if resp.status_code == 200:
                return "The API token is valid.", True
            return f"Unexpected response from VerseDB: HTTP {resp.status_code}", False
        except Exception as e:
            return f"Failed to connect to the API! {e}", False

    # ------------------------------------------------------------------ #
    # ComicTalker interface
    # ------------------------------------------------------------------ #

    def search_for_series(
        self,
        series_name: str,
        callback: Callable[[int, int], None] | None = None,
        refresh_cache: bool = False,
        literal: bool = False,
        series_match_thresh: int = 90,
        *,
        on_rate_limit: RLCallBack | None = None,
    ) -> list[ComicSeries]:
        # Meilisearch tokenizes punctuation itself (Spider-Man -> spider + man), so send the
        # query near-verbatim. ComicTagger's sanitize_title drops the hyphen with no space
        # ("spiderman"), which mashes two tokens into one and degrades relevance on this index.
        search_series_name = series_name.strip()
        logger.info("%s searching: %s", self.name, search_series_name)

        cvc = ComicCacher(self.cache_folder, self.version)
        if not refresh_cache and not literal:
            cached = cvc.get_search_results(self.id, search_series_name)
            if len(cached) > 0:
                return [self._format_series(json.loads(x[0].data)) for x in cached]

        params = {"q": search_series_name, "limit": SERIES_PAGE_LIMIT, "page": 1}
        response = self._get_content(self._url("series"), params, on_rate_limit=on_rate_limit)
        results: list[dict[str, Any]] = list(response.get("data") or [])
        meta = response.get("meta") or {}
        last_page = int(meta.get("last_page", 1) or 1)
        total = min(int(meta.get("total", len(results)) or len(results)), MAX_SEARCH_PAGES * SERIES_PAGE_LIMIT)

        if callback is not None:
            callback(len(results), total)

        page = 1
        while page < min(last_page, MAX_SEARCH_PAGES):
            if not literal and results:
                stop = any(
                    not utils.titles_match(
                        search_series_name, r.get("name") or r.get("display_name") or "", series_match_thresh
                    )
                    for r in response.get("data") or []
                )
                if stop:
                    break
            page += 1
            params["page"] = page
            response = self._get_content(self._url("series"), params, on_rate_limit=on_rate_limit)
            results.extend(response.get("data") or [])
            if callback is not None:
                callback(len(results), total)

        # a series can repeat across pages, and the search cache rejects duplicate ids
        results = list({r["id"]: r for r in results if r.get("id")}.values())
        cvc.add_search_results(
            self.id,
            search_series_name,
            [CCSeries(id=str(r["id"]), data=json.dumps(r).encode("utf-8")) for r in results],
            False,
        )
        for r in results:
            self._refresh_issue_count(cvc, r)
        return [self._format_series(r) for r in results]

    def fetch_comic_data(
        self,
        issue_id: str | None = None,
        series_id: str | None = None,
        issue_number: str = "",
        *,
        on_rate_limit: RLCallBack | None = None,
    ) -> GenericMetadata:
        if issue_id:
            return self._fetch_issue_by_id(issue_id, on_rate_limit=on_rate_limit)
        if series_id and issue_number:
            return self._fetch_issue_by_series_and_number(series_id, issue_number, on_rate_limit=on_rate_limit)
        return GenericMetadata()

    def fetch_series(self, series_id: str, *, on_rate_limit: RLCallBack | None = None) -> ComicSeries:
        return self._format_series(self._fetch_series_record(series_id, on_rate_limit=on_rate_limit))

    def fetch_issues_in_series(
        self, series_id: str, *, on_rate_limit: RLCallBack | None = None
    ) -> list[GenericMetadata]:
        logger.debug("Fetching all issues in series: %s", series_id)
        cvc = ComicCacher(self.cache_folder, self.version)
        cached_issues = [json.loads(x[0].data) for x in cvc.get_series_issues_info(str(series_id), self.id)]
        cached_series = cvc.get_series_info(str(series_id), self.id)

        if cached_issues:
            if cached_series is not None:
                issue_count = json.loads(cached_series[0].data).get("cached_issues_count")
            else:
                # only a search or fetch_series caches the series; each issue carries the count too
                issue_count = max(
                    utils.xlate_int((r.get("series") or {}).get("cached_issues_count")) or 0 for r in cached_issues
                )
            if len(cached_issues) == issue_count:
                return [self._map_issue_list(r) for r in cached_issues]

        # include=series is required: the issue list omits the nested series block
        # unless asked, leaving series name and volume empty.
        params = {
            "series_id": series_id,
            "include": "series",
            "limit": ISSUE_PAGE_LIMIT,
            "page": 1,
            "sort": "issue_number",
            "direction": "asc",
        }
        response = self._get_content(self._url("issues"), params, on_rate_limit=on_rate_limit)
        results: list[dict[str, Any]] = list(response.get("data") or [])
        last_page = int((response.get("meta") or {}).get("last_page", 1) or 1)

        page = 1
        while page < last_page:
            page += 1
            params["page"] = page
            response = self._get_content(self._url("issues"), params, on_rate_limit=on_rate_limit)
            results.extend(response.get("data") or [])

        cvc.add_issues_info(
            self.id,
            [
                CCIssue(id=str(r["id"]), series_id=str(series_id), data=json.dumps(r).encode("utf-8"))
                for r in results
                if r.get("id")
            ],
            False,
        )
        return [self._map_issue_list(r) for r in results]

    def fetch_issues_by_series_issue_num_and_year(
        self,
        series_id_list: list[str],
        issue_number: str,
        year: str | int | None,
        *,
        on_rate_limit: RLCallBack | None = None,
    ) -> list[GenericMetadata]:
        int_year = utils.xlate_int(year)
        results: list[GenericMetadata] = []
        for series_id in series_id_list:
            issues = self.fetch_issues_in_series(series_id, on_rate_limit=on_rate_limit)
            for md in self._match_issue_number(issues, issue_number):
                if int_year is not None and md.year is not None and md.year != int_year:
                    continue
                results.append(md)
                break
        return results

    # ------------------------------------------------------------------ #
    # Series helpers
    # ------------------------------------------------------------------ #

    def _fetch_series_record(self, series_id: str, *, on_rate_limit: RLCallBack | None = None) -> dict[str, Any]:
        cvc = ComicCacher(self.cache_folder, self.version)
        cached = cvc.get_series_info(str(series_id), self.id)
        if cached is not None and cached[1]:
            return cast("dict[str, Any]", json.loads(cached[0].data))

        record = self._get_content(self._url(f"series/{series_id}"), on_rate_limit=on_rate_limit).get("data") or {}
        if record.get("id"):
            cvc.add_series_info(
                self.id,
                CCSeries(id=str(record["id"]), data=json.dumps(record).encode("utf-8")),
                True,
            )
        return record

    @staticmethod
    def _refresh_issue_count(cvc: ComicCacher, record: dict[str, Any]) -> None:
        # The cache won't replace a complete series with a search result, so without this its issue
        # count never changes and fetch_issues_in_series keeps missing new issues.
        count = record.get("cached_issues_count")
        cached = cvc.get_series_info(str(record["id"]), VerseDBTalker.id)
        if count is None or cached is None or not cached[1]:
            return
        series = json.loads(cached[0].data)
        if series.get("cached_issues_count") != count:
            series["cached_issues_count"] = count
            cvc.add_series_info(
                VerseDBTalker.id, CCSeries(id=str(record["id"]), data=json.dumps(series).encode("utf-8")), True
            )

    def _format_series(self, record: dict[str, Any]) -> ComicSeries:
        series = ComicSeries(
            id=str(record.get("id") or ""),
            name=utils.xlate(record.get("name")) or utils.xlate(record.get("display_name")) or "",
            aliases=set(record.get("aliases") or []),
            count_of_issues=utils.xlate_int(record.get("cached_issues_count")),
            count_of_volumes=None,
            description=utils.xlate(record.get("publisher_description")) or "",
            image_url=self._cover_url(record),
            publisher=self._publisher_name(record),
            start_year=utils.xlate_int(record.get("start_year")),
            format=utils.xlate(record.get("format")),
        )
        slug = record.get("slug")
        if slug and record.get("id"):
            try:
                series.web_links = [parse_url(f"{self._site_url()}/series/{record.get('id')}/{slug}")]
            except LocationParseError:
                ...
        return series

    # ------------------------------------------------------------------ #
    # Issue helpers
    # ------------------------------------------------------------------ #

    def _fetch_issue_by_id(self, issue_id: str, *, on_rate_limit: RLCallBack | None = None) -> GenericMetadata:
        cvc = ComicCacher(self.cache_folder, self.version)
        cached = cvc.get_issue_info(issue_id, self.id)
        if cached is not None and cached[1]:
            record = json.loads(cached[0].data)
            # variants are missing if the setting was off, and empty if fetching them failed
            if not self._needs_variants(record):
                return self._map_issue_detail(record)
        else:
            record = self._get_content(self._url(f"issues/{issue_id}"), on_rate_limit=on_rate_limit).get("data") or {}
        if record:
            if self._needs_variants(record):
                record["variants"] = self._fetch_variants(record.get("id") or issue_id, on_rate_limit=on_rate_limit)
            cvc.add_issues_info(
                self.id,
                [
                    CCIssue(
                        id=str(record.get("id") or issue_id),
                        series_id=str(record.get("series_id") or ""),
                        data=json.dumps(record).encode("utf-8"),
                    )
                ],
                True,
            )
        return self._map_issue_detail(record)

    def _needs_variants(self, record: dict[str, Any]) -> bool:
        return (
            self.fetch_variant_covers
            and not record.get("variants")
            and bool(utils.xlate_int(record.get("variant_count")))
        )

    def _fetch_variants(self, issue_id: Any, *, on_rate_limit: RLCallBack | None = None) -> list[dict[str, Any]]:
        # Treat any failure as "no variants": this is optional enrichment and must never
        # break a tagging run.
        try:
            response = self._get_content(self._url(f"issues/{issue_id}/variants"), on_rate_limit=on_rate_limit)
        except TalkerError as e:
            logger.debug("%s could not fetch variants for issue %s: %s", self.name, issue_id, e)
            return []
        return list(response.get("data") or [])

    def _fetch_issue_by_series_and_number(
        self, series_id: str, issue_number: str, *, on_rate_limit: RLCallBack | None = None
    ) -> GenericMetadata:
        issues = self.fetch_issues_in_series(series_id, on_rate_limit=on_rate_limit)
        for md in self._match_issue_number(issues, issue_number):
            if md.issue_id is not None:
                return self._fetch_issue_by_id(md.issue_id, on_rate_limit=on_rate_limit)
        return GenericMetadata()

    def _map_issue_list(self, issue: dict[str, Any]) -> GenericMetadata:
        """Partial metadata from the issue list resource (no credits/characters)."""
        series = issue.get("series") or {}
        md = GenericMetadata(
            data_origin=MetadataOrigin(self.id, self.name),
            issue_id=utils.xlate(issue.get("id")),
            series_id=utils.xlate(issue.get("series_id")),
            issue=utils.xlate(self._issue_number(issue.get("issue_number"))),
            title=utils.xlate(issue.get("name")),
            series=utils.xlate(series.get("name")),
        )
        md.volume = utils.xlate_int(series.get("volume_number"))
        if self.use_series_start_as_volume:
            md.volume = utils.xlate_int(series.get("start_year"))
        md.issue_count = utils.xlate_int(series.get("cached_issues_count"))
        md.format = utils.xlate(series.get("format"))
        # a cached detail record has the publisher on the issue, not in the series block
        md.publisher = utils.xlate(series.get("publisher_name")) or utils.xlate(
            (issue.get("publisher") or {}).get("name")
        )
        self._apply_date(md, issue.get("cover_date"), issue.get("release_date"))
        self._apply_cover(md, issue)
        return md

    def _map_issue_detail(self, issue: dict[str, Any]) -> GenericMetadata:
        if not issue:
            return GenericMetadata()
        series = issue.get("series") or {}
        md = GenericMetadata(
            data_origin=MetadataOrigin(self.id, self.name),
            issue_id=utils.xlate(issue.get("id")),
            series_id=utils.xlate(issue.get("series_id")),
            issue=utils.xlate(self._issue_number(issue.get("issue_number"))),
            title=utils.xlate(issue.get("name")),
            series=utils.xlate(series.get("name")),
            series_aliases=set(series.get("aliases") or []),
            description=utils.xlate(issue.get("solicitation")),
            issue_count=utils.xlate_int(series.get("cached_issues_count")),
            maturity_rating=self._age_rating(issue),
            page_count=utils.xlate_int(issue.get("page_count")),
            language=utils.xlate(series.get("language")),
            format=utils.xlate(series.get("format")),
        )

        publisher = issue.get("publisher") or {}
        md.publisher = utils.xlate(publisher.get("name"))
        imprint = issue.get("imprint") or {}
        md.imprint = utils.xlate(imprint.get("name"))
        # the issue's "title" block is its franchise (Batman), not the issue's own name
        franchise = issue.get("title") or {}
        if franchise.get("name"):
            md.series_groups = [franchise["name"]]

        md.volume = utils.xlate_int(series.get("volume_number"))
        if self.use_series_start_as_volume:
            md.volume = utils.xlate_int(series.get("start_year"))

        md.genres = {g["name"] for g in series.get("genres") or [] if g.get("name")}
        md.price = utils.xlate_float(issue.get("price"))
        md.gtin = utils.xlate(issue.get("isbn")) or utils.xlate(issue.get("upc")) or utils.xlate(issue.get("ean"))
        md.critical_rating = utils.xlate_float(issue.get("average_rating"))
        md.manga = self._manga_flag(series.get("medium"))

        self._apply_date(md, issue.get("cover_date"), issue.get("release_date"))
        self._apply_cover(md, issue)

        for variant in issue.get("variants") or []:
            url = self._cover_url(variant)
            if url:
                md._alternate_images.append(ImageHash(URL=url, Hash=0, Kind=""))

        for character in issue.get("characters") or []:
            if character.get("name"):
                md.characters.add(character["name"])
        for team in issue.get("teams") or []:
            if team.get("name"):
                md.teams.add(team["name"])
        for arc in issue.get("story_arcs") or []:
            if arc.get("name"):
                md.story_arcs.append(arc["name"])
        for creator in issue.get("creators") or []:
            if creator.get("name"):
                md.add_credit(creator["name"], creator.get("role") or "", False)
        md.locations = self._split_locations(issue.get("locations"))

        slug = issue.get("slug")
        if slug and issue.get("id"):
            try:
                md.web_links = [parse_url(f"{self._site_url()}/issue/{issue['id']}/{slug}")]
            except LocationParseError:
                ...
        return md

    # ------------------------------------------------------------------ #
    # Shared mapping utilities
    # ------------------------------------------------------------------ #

    @staticmethod
    def _issue_number(raw: Any) -> str:
        try:
            return IssueString(None if raw is None else str(raw)).as_string()
        except (IndexError, ValueError):  # IssueString can't parse "-" or a superscript digit
            return ""

    @classmethod
    def _match_issue_number(cls, issues: list[GenericMetadata], issue_number: str) -> list[GenericMetadata]:
        wanted = cls._issue_number(issue_number).casefold()
        matches = [md for md in issues if cls._issue_number(md.issue).casefold() == wanted]
        # a one-shot may have no number in VerseDB, while ComicTagger looks for #1
        if not matches and wanted == "1" and len(issues) == 1 and not issues[0].issue:
            return issues
        return matches

    @staticmethod
    def _age_rating(issue: dict[str, Any]) -> str | None:
        min_age = utils.xlate_int(issue.get("min_age"))
        if min_age is None:
            min_age = utils.xlate_int((issue.get("series") or {}).get("min_age"))
        if min_age is None:
            return None
        if min_age == 0:
            return "Everyone"
        # ComicInfo has no rating that fits ages 1 to 11
        return next((rating for age, rating in AGE_RATINGS if min_age >= age), None)

    @staticmethod
    def _apply_date(md: GenericMetadata, cover_date: str | None, release_date: str | None) -> None:
        date_str = cover_date or release_date
        if date_str:
            md.day, md.month, md.year = utils.parse_date_str(date_str)

    @staticmethod
    def _apply_cover(md: GenericMetadata, record: dict[str, Any]) -> None:
        url = (record.get("images") or {}).get("cover_lg") or record.get("cover_url")
        if url:
            md._cover_image = ImageHash(URL=url, Hash=0, Kind="")

    @staticmethod
    def _cover_url(record: dict[str, Any]) -> str:
        return (record.get("images") or {}).get("cover_lg") or record.get("cover_url") or ""

    @staticmethod
    def _publisher_name(record: dict[str, Any]) -> str:
        if record.get("publisher_name"):
            return record["publisher_name"]
        publisher = record.get("publisher") or {}
        return publisher.get("name") or ""

    @staticmethod
    def _manga_flag(medium: str | None) -> str | None:
        if medium in RTL_MEDIUMS:
            return "YesAndRightToLeft"
        if medium in MANGA_FAMILY_MEDIUMS:
            return "Yes"
        return None

    @staticmethod
    def _split_locations(raw: Any) -> set[str]:
        if not isinstance(raw, str):
            return set()
        # locations is free text; a semicolon, when present, separates entries that
        # themselves contain commas ("Colville, Missouri; Daniel's Truck Stop")
        delimiter = ";" if ";" in raw else ","
        return {loc.strip() for loc in raw.split(delimiter) if loc.strip()}

    # ------------------------------------------------------------------ #
    # HTTP
    # ------------------------------------------------------------------ #

    def _site_url(self) -> str:
        # api_url is the versioned /api/v1 path (or the bare /api alias); web links live at the site root
        return self.api_url.rstrip("/").removesuffix("/v1").removesuffix("/api")

    def _url(self, path: str) -> str:
        return self.api_url.rstrip("/") + "/" + path.lstrip("/")

    def _get_content(
        self, url: str, params: dict[str, Any] | None = None, *, on_rate_limit: RLCallBack | None = None
    ) -> dict[str, Any]:
        response = self._get_url_content(url, params or {}, on_rate_limit=on_rate_limit)
        if not isinstance(response, dict):
            raise TalkerDataError(self.name, 1, "VerseDB returned an unexpected response.")
        if response.get("message") and "data" not in response:
            logger.debug("%s query failed: %s", self.name, response["message"])
            raise TalkerNetworkError(self.name, 0, str(response["message"]))
        return response

    def _get_url_content(self, url: str, params: dict[str, Any], *, on_rate_limit: RLCallBack | None = None) -> Any:
        self._respect_interval()
        for tries in range(1, MAX_TRIES + 1):
            try:
                resp = requests.get(
                    url,
                    params=params,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Accept": "application/json",
                        "user-agent": "comictagger/" + self.version,
                    },
                    timeout=30,
                )
                self._last_request_ts = time.time()

                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in (401, 403):
                    raise TalkerNetworkError(
                        self.name, 2, "Access denied. Check your VerseDB API token and that it has the read:public scope."
                    )
                if resp.status_code == 404:
                    raise TalkerNetworkError(self.name, 0, "VerseDB returned 404 (not found).")
                if tries == MAX_TRIES and (resp.status_code == 429 or resp.status_code >= 500):
                    break
                if resp.status_code == 429:
                    wait = self._retry_after(resp.headers.get("Retry-After"))
                    logger.warning("%s rate limit hit, waiting %s seconds", self.name, wait)
                    self._wait_for_rate_limit(on_rate_limit, wait)
                    continue
                if resp.status_code >= 500:
                    logger.debug("Try #%d: HTTP %d", tries, resp.status_code)
                    time.sleep(1)
                    continue
                # Unhandled status (e.g. 400/422): surface it instead of failing opaquely.
                raise TalkerNetworkError(self.name, 0, f"Unexpected response from VerseDB: HTTP {resp.status_code}")
            except requests.exceptions.Timeout:
                logger.debug("Connection to %s timed out.", self.name)
                raise TalkerNetworkError(self.name, 4)
            # requests' JSONDecodeError is also a RequestException, so this has to come first
            except json.JSONDecodeError:
                logger.debug("JSON decode error", exc_info=True)
                raise TalkerDataError(self.name, 2, "VerseDB did not provide json")
            except requests.exceptions.RequestException as e:
                logger.debug("Request exception: %s", e)
                raise TalkerNetworkError(self.name, 0, str(e)) from e

        raise TalkerNetworkError(self.name, 5, "Retries exhausted (rate limit or server error).")

    @staticmethod
    def _retry_after(value: str | None) -> int:
        try:
            return min(int(value or 5), 60)
        except ValueError:  # Retry-After may also be an HTTP date
            return 5

    @staticmethod
    def _wait_for_rate_limit(on_rate_limit: RLCallBack | None, wait: float) -> None:
        remaining = float(wait)
        while remaining > 0:
            delay = remaining
            if on_rate_limit is not None:
                if on_rate_limit.interval > 0:
                    delay = min(remaining, on_rate_limit.interval)
                # the host cancels a run by raising from this callback, so let exceptions through
                on_rate_limit.callback(remaining, delay)
            time.sleep(delay)
            remaining -= delay

    def _respect_interval(self) -> None:
        if self.min_request_interval <= 0:
            return
        elapsed = time.time() - self._last_request_ts
        if 0 < elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
