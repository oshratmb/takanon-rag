"""בדיקת חיבור לאינדקס הווקטורים בענן (Pinecone): יצירת האינדקס אם צריך, שמירת וקטור בדיקה."""
import vectors

TEST_ID = "TEST-0"

print("מתחבר ל-Pinecone ומוודא שהאינדקס קיים...")
vectors.init_index()
print("החיבור הצליח.\n")

print(f"מספר וקטורים באינדקס לפני ההוספה: {vectors.count_vectors()}")

print(f"מוסיף וקטור בדיקה '{TEST_ID}'...")
dummy_values = [0.0] * (vectors.DIMENSION - 1) + [1.0]  # Pinecone rejects all-zero vectors
vectors.upsert_vector(TEST_ID, dummy_values, {"note": "dummy test vector"})
print(f"מספר וקטורים באינדקס אחרי ההוספה: {vectors.count_vectors()}")

print("\nהבדיקה הושלמה בהצלחה - החיבור לאינדקס הווקטורים בענן תקין.")
