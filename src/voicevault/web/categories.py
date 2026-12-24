"""JSON API for the categories of recordings (design §19). Writes need ``X-VoiceVault: 1`` like the rest.

Categories only label recordings: they never touch jobs, so everything is allowed while processing runs.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from voicevault.web.deps import open_db
from voicevault.web.library import MAX_DB_ID

if TYPE_CHECKING:
    from voicevault.db import Repository
    from voicevault.models import Category

router = APIRouter(prefix="/api")

NOT_FOUND = "カテゴリが見つかりません。"


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CategoryCreate(_Body):
    name: str = Field(max_length=1000)  # the real limit (with a Japanese message) is the repository's
    color: StrictInt | None = None


class CategoryPatch(_Body):
    name: str | None = Field(default=None, max_length=1000)
    color: StrictInt | None = None


class CategoryOrder(_Body):
    ids: list[StrictInt] = Field(max_length=10_000)


def _category_dict(repo: Repository, category: Category) -> dict:
    return {**_fields(category), "count": repo.category_counts().get(category.id, 0)}


def _fields(category: Category) -> dict:
    d = asdict(category)
    del d["created_at"]
    return d


def _categories(repo: Repository) -> list[dict]:
    counts = repo.category_counts()
    return [{**_fields(c), "count": counts.get(c.id, 0)} for c in repo.list_categories()]


def _check_id(cid: int) -> int:
    if not 0 < cid <= MAX_DB_ID:
        raise HTTPException(404, NOT_FOUND)
    return cid


@router.get("/categories")
def list_categories(request: Request) -> dict:
    with open_db(request) as repo:
        return {"categories": _categories(repo), "uncategorized": repo.category_counts()[None]}


@router.post("/categories")
def create_category(request: Request, body: CategoryCreate) -> dict:
    with open_db(request) as repo:
        try:
            category = repo.add_category(body.name, color=body.color)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return {"category": _category_dict(repo, category)}


@router.put("/categories/order")
def order_categories(request: Request, body: CategoryOrder) -> dict:
    with open_db(request) as repo:
        try:
            repo.reorder_categories(body.ids)
        except ValueError as e:  # the list changed on another screen
            raise HTTPException(409, str(e)) from None
        return {"categories": _categories(repo)}


@router.patch("/categories/{cid}")
def update_category(request: Request, cid: int, body: CategoryPatch) -> dict:
    with open_db(request) as repo:
        try:
            category = repo.update_category(_check_id(cid), name=body.name, color=body.color)
        except LookupError:
            raise HTTPException(404, NOT_FOUND) from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return {"category": _category_dict(repo, category)}


@router.delete("/categories/{cid}")
def delete_category(request: Request, cid: int) -> dict:
    with open_db(request) as repo:
        try:
            count = repo.delete_category(_check_id(cid))
        except LookupError:
            raise HTTPException(404, NOT_FOUND) from None
    return {"deleted": True, "uncategorized": count}
