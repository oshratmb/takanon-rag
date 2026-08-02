"""בדיקת חיבור למסד הנתונים בענן (Neon): הוספת סעיף בדיקה, קריאה חזרה, מחיקה."""
import db

TEST_SECTION_NUMBER = "TEST-0"

print("מתחבר למסד הנתונים ומוודא שהטבלה קיימת...")
db.init_db()
print("החיבור הצליח.\n")

print(f"מספר סעיפים במסד לפני ההוספה: {db.count_sections()}")

print(f"מוסיף סעיף בדיקה '{TEST_SECTION_NUMBER}'...")
db.upsert_section(TEST_SECTION_NUMBER, "פרק בדיקה", "זהו טקסט בדיקה בלבד.")
print(f"מספר סעיפים במסד אחרי ההוספה: {db.count_sections()}")

print(f"קורא בחזרה את הסעיף '{TEST_SECTION_NUMBER}'...")
row = db.get_section(TEST_SECTION_NUMBER)
print(f"נמצא: {row}\n")

print(f"מוחק את סעיף הבדיקה '{TEST_SECTION_NUMBER}'...")
db.delete_section(TEST_SECTION_NUMBER)
print(f"מספר סעיפים במסד אחרי המחיקה: {db.count_sections()}")

print("\nהבדיקה הושלמה בהצלחה - החיבור למסד הנתונים בענן תקין.")
