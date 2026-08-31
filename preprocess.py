import pandas as pd
import numpy as np
import os

# 1. Pastikan folder output ada
os.makedirs("data/processed", exist_ok=True)

# 2. Path data mentah
RAW_DATA_PATH = "data/raw/Datafiniti_Hotel_Reviews.csv"

print(f"Membaca dataset dari: {RAW_DATA_PATH} ...")
df = pd.read_csv(RAW_DATA_PATH)
print(f"Total baris mentah: {len(df)}")

# ==========================================
# A. PEMBERSIHAN DATA DASAR
# ==========================================
# Deteksi kolom nama user yang tersedia di dataset Datafiniti
col_user = 'reviews.username' if 'reviews.username' in df.columns else 'reviews.userCity'
col_rating = 'reviews.rating'
col_hotel = 'name'
col_city = 'city'
col_category = 'categories'

# Hapus data yang tidak memiliki Hotel, User, atau Rating
df = df.dropna(subset=[col_hotel, col_user, col_rating]).copy()

# ==========================================
# B. ENCODING ID NUMERIK
# ==========================================
df['hotel_id'] = pd.factorize(df[col_hotel])[0]
df['user_id'] = pd.factorize(df[col_user])[0]
df['rating'] = pd.to_numeric(df[col_rating], errors='coerce')
df = df.dropna(subset=['rating'])

# ==========================================
# C. FILE 1: METADATA HOTEL (hotels.csv)
# ==========================================
print("\n[1/2] Membuat metadata hotel...")
hotels_df = df.drop_duplicates(subset=['hotel_id'])[['hotel_id', col_hotel, col_city, col_category]].copy()
hotels_df.columns = ['hotel_id', 'hotel_name', 'city', 'categories']

hotels_df['city'] = hotels_df['city'].fillna('')
hotels_df['categories'] = hotels_df['categories'].fillna('')

# Gabungkan teks menjadi 1 fitur untuk Content-Based Filtering nanti
hotels_df['content_features'] = (
    hotels_df['hotel_name'] + " " + 
    hotels_df['city'] + " " + 
    hotels_df['categories']
).str.lower()

hotels_df.to_csv("data/processed/hotels.csv", index=False)
print(f"-> Berhasil menyimpan {len(hotels_df)} hotel unik ke 'data/processed/hotels.csv'")

# ==========================================
# D. FILE 2: RIWAYAT RATING (ratings.csv)
# ==========================================
print("\n[2/2] Membuat data rating interaksi...")
ratings_df = df[['user_id', 'hotel_id', 'rating']].copy()

# Jika user mereview hotel yang sama > 1 kali, ambil rata-ratanya
ratings_df = ratings_df.groupby(['user_id', 'hotel_id'], as_index=False)['rating'].mean()

ratings_df.to_csv("data/processed/ratings.csv", index=False)
print(f"-> Berhasil menyimpan {len(ratings_df)} data rating ke 'data/processed/ratings.csv'")

print("\n Selesai! Data siap untuk tahap Modeling.")