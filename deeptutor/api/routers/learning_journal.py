"""Conversational learning journal: read overview, end the current mission."""

from fastapi import APIRouter, HTTPException

from deeptutor.services.learning_journal import get_learning_journal_store

router = APIRouter()

_READ_FAILED = "Learning journal could not be read. Its original file has been preserved."
_WRITE_FAILED = "Learning journal could not be updated. Its original file has been preserved."


@router.get("")
def overview():
    try:
        return get_learning_journal_store().overview()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=_READ_FAILED) from exc


@router.post("/clear-mission")
def clear_mission():
    """End the mission and its handoff while keeping confirmed records."""

    try:
        result = get_learning_journal_store().clear_mission()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=_WRITE_FAILED) from exc
    if not result.accepted:
        raise HTTPException(status_code=409, detail=result.message)
    return get_learning_journal_store().overview()
