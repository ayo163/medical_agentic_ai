import argparse
import hashlib
import pandas as pd
from io import BytesIO
from pathlib import Path
from fastapi import UploadFile, HTTPException

from database import BASE_DIR, create_collection


DATA_DIR = BASE_DIR / "data"


# Load dataset with dynamic sampling
import pandas as pd
import uuid

from pathlib import Path
from fastapi import UploadFile, HTTPException


def read_uploaded_file(file: UploadFile):

    extension = Path(file.filename or "").suffix.lower()

    # Reset file pointer
    file.file.seek(0)

    try:

        if extension == ".csv":

            df = pd.read_csv(file.file)

        elif extension == ".xlsx":

            df = pd.read_excel(file.file)

        else:

            raise HTTPException(
                status_code=400,
                detail="Only CSV and XLSX files are supported"
            )

    except EmptyDataError:

        raise HTTPException(
            status_code=400,
            detail=f"File '{file.filename}' is empty or contains no readable columns."
        )

    except ParserError:

        raise HTTPException(
            status_code=400,
            detail="Invalid CSV file format"
        )

    # Check if dataset contains records
    if df.empty:

        raise HTTPException(
            status_code=400,
            detail="Dataset contains no records"
        )

    return df.fillna("")

def store_documents(df, collection, filename):

    if "combined_text" not in df.columns:

        df["combined_text"] = df.apply(
            lambda row: "\n".join(
                f"{column}: {value}"
                for column, value in row.items()
            ),
            axis=1
        )

    documents = df["combined_text"].astype(str).tolist()

    ids = [
        str(uuid.uuid4())
        for _ in range(len(df))
    ]

    metadatas = [
        {"filename": filename}
        for _ in range(len(df))
    ]

    batch_size = 100

    for i in range(0, len(documents), batch_size):

        collection.add(
            documents=documents[i:i + batch_size],
            ids=ids[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size]
        )

    return len(documents)