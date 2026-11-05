from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    Float,
    String
)
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./predictive_maintenance.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, index=True)
    engine_id = Column(Integer, nullable=False)
    cycle = Column(Float, nullable=False)

    rf_rul = Column(Float)
    rf_failure_probability = Column(Float)

    ann_rul = Column(Float)
    ann_failure_probability = Column(Float)

    rf_status = Column(String)
    ann_status = Column(String)