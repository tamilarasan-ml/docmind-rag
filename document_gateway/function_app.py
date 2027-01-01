import azure.functions as func

from routes import register_routes

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

register_routes(app)


@app.route(route="health", methods=["GET"])
def health(req: func.HttpRequest) -> func.HttpResponse:
    return func.HttpResponse(
        '{"status":"healthy","service":"docmind-document-gateway"}',
        status_code=200,
        mimetype="application/json",
    )
