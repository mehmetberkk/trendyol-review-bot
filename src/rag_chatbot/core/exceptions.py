from http import HTTPStatus


class AppError(Exception):
    """Base domain exception mapped to an RFC 7807 ProblemDetail response."""

    def __init__(
        self,
        *,
        status_code: int,
        error_type: str,
        title: str,
        detail: str,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.error_type = error_type
        self.title = title
        self.detail = detail


class InvalidPathError(AppError):
    """Raised when a user-supplied file path escapes the allowed data directory."""

    def __init__(
        self,
        detail: str = "Invalid dataset path outside allowed data directory.",
    ) -> None:
        super().__init__(
            status_code=HTTPStatus.BAD_REQUEST,
            error_type="urn:rag-chatbot:error:invalid-path",
            title="Invalid Dataset Path",
            detail=detail,
        )


class DatasetNotFoundError(AppError):
    """Raised when the requested JSONL review dataset file does not exist."""

    def __init__(
        self,
        detail: str = "Dataset file not found. Run scripts/scrape_reviews.py first.",
    ) -> None:
        super().__init__(
            status_code=HTTPStatus.NOT_FOUND,
            error_type="urn:rag-chatbot:error:dataset-not-found",
            title="Dataset File Not Found",
            detail=detail,
        )


class LLMUnavailableError(AppError):
    """Raised when the LLM key is missing or the upstream LLM call fails."""

    def __init__(
        self,
        detail: str = "LLM service is currently unavailable.",
    ) -> None:
        super().__init__(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            error_type="urn:rag-chatbot:error:llm-unavailable",
            title="LLM Service Unavailable",
            detail=detail,
        )


class VectorStoreError(AppError):
    """Raised when the local vector store cannot be initialized or queried."""

    def __init__(
        self,
        detail: str = "Vector store is currently unavailable.",
    ) -> None:
        super().__init__(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            error_type="urn:rag-chatbot:error:vector-store-unavailable",
            title="Vector Store Unavailable",
            detail=detail,
        )
