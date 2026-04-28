from pydantic import BaseModel
from typing import List, Optional

# --- Produtos ---
class ProductBase(BaseModel):
    name: Optional[str] = None
    quantity: Optional[int] = None
    price: Optional[float] = None

class ProductCreate(ProductBase):
    name: str
    quantity: int
    price: float

class ProductUpdate(ProductBase):
    pass

class Product(ProductBase):
    id: int

# --- Carrinho ---
class CartItem(BaseModel):
    product_id: int
    quantity: int

class Cart(BaseModel):
    id: int
    items: List[CartItem] = []

# --- Clientes ---
class ClienteBase(BaseModel):
    email: Optional[str] = None
    telemovel: Optional[str] = None
    cliente_id: Optional[str] = None

class ClienteCreate(ClienteBase):
    email: str
    telemovel: str
    cliente_id: str

class Cliente(ClienteBase):
    id: Optional[int] = None

# --- Compras ---
class ItemCompra(BaseModel):
    produto: str
    quantidade: float
    preco: float

class CompraCreate(BaseModel):
    cliente_email: str
    itens: List[ItemCompra]
    total: float

class Compra(BaseModel):
    id: int
    cliente_email: str
    total: float