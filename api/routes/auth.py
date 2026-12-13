import hashlib
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

router = APIRouter(prefix="/auth", tags=["auth"])
DB_PATH = Path(os.getenv("RARESIGHT_AUTH_DB", Path(__file__).resolve().parents[2] / "data" / "users.sqlite3")).resolve()

class Credentials(BaseModel):
    email: str
    password: str = Field(min_length=8, max_length=256)

    @field_validator("email")
    @classmethod
    def valid_email(cls, value):
        value = value.strip().casefold()
        if len(value) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("Enter a valid email address.")
        return value

class Signup(Credentials):
    name: str = Field(min_length=1, max_length=120)
    role: str = "Specialist Doctor"

    @field_validator("name")
    @classmethod
    def nonblank_name(cls, value):
        if not value.strip():
            raise ValueError("Name cannot be blank.")
        return value.strip()

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS users (
      id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE,
      password_hash BLOB NOT NULL, salt BLOB NOT NULL, role TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS sessions (
      token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL,
      expires_at TEXT NOT NULL, FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    """)
    return db

def issue_token(db, user_id):
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat()
    db.execute("INSERT INTO sessions VALUES (?, ?, ?)",
               (hashlib.sha256(token.encode()).hexdigest(), user_id, expires))
    db.commit()
    return token

def user_payload(row):
    return {"id": str(row["id"]), "name": row["name"], "email": row["email"], "role": row["role"]}

def authenticated_user(authorization):
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.casefold() != "bearer" or not token.strip():
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    token_hash = hashlib.sha256(token.strip().encode()).hexdigest()
    db = connect()
    try:
        row = db.execute("""SELECT users.* FROM sessions JOIN users ON users.id=sessions.user_id
            WHERE sessions.token_hash=? AND sessions.expires_at>?""",
            (token_hash, datetime.now(timezone.utc).isoformat())).fetchone()
        if row is None:
            raise HTTPException(status_code=401, detail="Your session expired. Sign in again.")
        return user_payload(row)
    finally:
        db.close()

@router.post("/signup")
def signup(payload: Signup):
    salt = secrets.token_bytes(16)
    password_hash = hashlib.pbkdf2_hmac("sha256", payload.password.encode(), salt, 310_000)
    db = connect()
    try:
        cur = db.execute("INSERT INTO users(name,email,password_hash,salt,role) VALUES(?,?,?,?,?)",
                         (payload.name, payload.email, password_hash, salt, payload.role.strip() or "Specialist Doctor"))
        row = db.execute("SELECT * FROM users WHERE id=?", (cur.lastrowid,)).fetchone()
        token = issue_token(db, row["id"])
        return {"access_token": token, "token_type": "bearer", "user": user_payload(row)}
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="An account with this email already exists.") from exc
    finally:
        db.close()

@router.post("/login")
def login(payload: Credentials):
    db = connect()
    try:
        row = db.execute("SELECT * FROM users WHERE email=?", (payload.email,)).fetchone()
        if row is None:
            raise HTTPException(status_code=401, detail="Email or password is incorrect.")
        check = hashlib.pbkdf2_hmac("sha256", payload.password.encode(), row["salt"], 310_000)
        if not secrets.compare_digest(check, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Email or password is incorrect.")
        token = issue_token(db, row["id"])
        return {"access_token": token, "token_type": "bearer", "user": user_payload(row)}
    finally:
        db.close()

def require_user(authorization: str | None = Header(default=None)):
    return authenticated_user(authorization)

@router.get("/me")
def me(user=Depends(require_user)):
    return {"user": user}
