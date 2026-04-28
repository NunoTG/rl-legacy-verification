import mysql.connector
import os
from typing import List, Optional
from schemas import Cliente, ClienteCreate, Compra, CompraCreate

DB_CONFIG = {
    "host": os.environ.get("DB_HOST", "database"),
    "user": os.environ.get("DB_USER", "root"),
    "password": os.environ.get("DB_PASS", "password"),
    "database": os.environ.get("DB_NAME", "mercearia_app_db"),
}


class ClienteManagerDB:
    def __init__(self):
        self.conn = mysql.connector.connect(**DB_CONFIG)
        self._create_table()

    def _create_table(self):
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS clientes (
                id INT AUTO_INCREMENT PRIMARY KEY,
                email VARCHAR(255) NOT NULL UNIQUE,
                telemovel VARCHAR(20),
                cliente_id VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.commit()

    def create(self, cliente_create: ClienteCreate) -> Cliente:
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT INTO clientes (email, telemovel, cliente_id)
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE telemovel=%s, cliente_id=%s
            """,
            (
                cliente_create.email,
                cliente_create.telemovel,
                cliente_create.cliente_id,
                cliente_create.telemovel,
                cliente_create.cliente_id,
            ),
        )
        self.conn.commit()
        return Cliente(
            email=cliente_create.email,
            telemovel=cliente_create.telemovel,
            cliente_id=cliente_create.cliente_id,
        )

    def get_all(self) -> List[dict]:
        cursor = self.conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM clientes ORDER BY created_at DESC")
        return cursor.fetchall()

    def count(self) -> int:
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM clientes")
        return cursor.fetchone()[0]


class CompraManagerDB:
    def __init__(self):
        self.conn = mysql.connector.connect(**DB_CONFIG)
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS compras (
                id INT AUTO_INCREMENT PRIMARY KEY,
                cliente_email VARCHAR(255),
                total FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS itens_compra (
                id INT AUTO_INCREMENT PRIMARY KEY,
                compra_id INT,
                produto VARCHAR(100),
                quantidade FLOAT,
                preco FLOAT,
                FOREIGN KEY (compra_id) REFERENCES compras(id)
            )
        """)
        self.conn.commit()

    def create(self, compra: CompraCreate) -> int:
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO compras (cliente_email, total) VALUES (%s, %s)",
            (compra.cliente_email, compra.total),
        )
        compra_id = cursor.lastrowid
        for item in compra.itens:
            cursor.execute(
                "INSERT INTO itens_compra (compra_id, produto, quantidade, preco) VALUES (%s, %s, %s, %s)",
                (compra_id, item.produto, item.quantidade, item.preco),
            )
        self.conn.commit()
        return compra_id

    def exists(self, compra_id: int) -> bool:
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM compras WHERE id = %s", (compra_id,))
        return cursor.fetchone()[0] > 0

    def get_by_email(self, cliente_email: str) -> List[dict]:
        cursor = self.conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT * FROM compras WHERE cliente_email = %s ORDER BY created_at DESC",
            (cliente_email,),
        )
        return cursor.fetchall()

    def count(self) -> int:
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM compras")
        return cursor.fetchone()[0]
