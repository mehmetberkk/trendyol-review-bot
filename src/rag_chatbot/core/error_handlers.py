import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_chatbot.core.exceptions import AppError

logger = logging.getLogger(__name__)

PROBLEM_JSON_MEDIA_TYPE = "application/problem+json"
VALIDATION_ERROR_TYPE = "urn:rag-chatbot:error:validation-error"
HTTP_ERROR_TYPE = "urn:rag-chatbot:error:http-error"
INTERNAL_ERROR_TYPE = "urn:rag-chatbot:error:internal-server-error"


def build_problem_response(
    *,
    status_code: int,
    error_type: str,
    title: str,
    detail: str,
    instance: str,
    invalid_params: list[dict[str, str]] | None = None,
) -> JSONResponse:
    """Build an RFC 7807 compliant JSONResponse."""
    body: dict[str, Any] = {
        "type": error_type,
        "title": title,
        "status": status_code,
        "detail": detail,
        "instance": instance,
    }
    if invalid_params is not None:
        body["invalidParams"] = invalid_params
    return JSONResponse(status_code=status_code, content=body, media_type=PROBLEM_JSON_MEDIA_TYPE)


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized RFC 7807 exception handlers on a FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return build_problem_response(
            status_code=exc.status_code,
            error_type=exc.error_type,
            title=exc.title,
            detail=exc.detail,
            instance=str(request.url.path),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        invalid_params = [
            {
                "name": ".".join(str(part) for part in err.get("loc", ())),
                "reason": str(err.get("msg", "Invalid value")),
            }
            for err in exc.errors()
        ]
        return build_problem_response(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            error_type=VALIDATION_ERROR_TYPE,
            title="Validation Error",
            detail="One or more request parameters failed validation.",
            instance=str(request.url.path),
            invalid_params=invalid_params,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        try:
            title = HTTPStatus(exc.status_code).phrase
        except ValueError:
            title = "HTTP Error"
        return build_problem_response(
            status_code=exc.status_code,
            error_type=HTTP_ERROR_TYPE,
            title=title,
            detail=str(exc.detail),
            instance=str(request.url.path),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled application error on %s", request.url.path, exc_info=exc)
        return build_problem_response(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            error_type=INTERNAL_ERROR_TYPE,
            title="Internal Server Error",
            detail="An unexpected internal error occurred.",
            instance=str(request.url.path),
        )
