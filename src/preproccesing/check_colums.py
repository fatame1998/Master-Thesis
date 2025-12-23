import pandas as pd

excel_path = r"C:\Users\Fatemeh\Desktop\test1-thesis\images\food.pics.extended.database (Stand 2022).xlsx"

#third row of excel use as columns name
df = pd.read_excel(excel_path, sheet_name=0, header=1)

# print the columns name
print(df.columns.tolist())