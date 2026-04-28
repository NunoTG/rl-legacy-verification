from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from schemas import ClienteCreate, CompraCreate
from managers_db import ClienteManagerDB, CompraManagerDB

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

cliente_manager = ClienteManagerDB()
compra_manager = CompraManagerDB()


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/cliente")
async def criar_cliente(cliente: ClienteCreate):
    novo_cliente = cliente_manager.create(cliente)
    print(f"Cliente registado na BD: {novo_cliente.email}")
    return {"message": f"Cliente {novo_cliente.cliente_id} registado com sucesso!"}


@app.post("/api/compra")
async def criar_compra(compra: CompraCreate):
    compra_id = compra_manager.create(compra)
    print(f"Compra registada na BD: id={compra_id}, cliente={compra.cliente_email}, total={compra.total:.2f}")
    return {
        "message": f"Purchase completed! Total: €{compra.total:.2f}",
        "compra_id": compra_id,
    }
