"""支持 `python -m llm_gateway` 直接启动网关。"""

import uvicorn

from llm_gateway.config import get_settings


def main() -> None:
    settings = get_settings()
    # factory=True：让 uvicorn 调用 create_app() 来创建应用，而不是导入一个现成的 app 对象
    uvicorn.run(
        "llm_gateway.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
    )


if __name__ == "__main__":
    main()
