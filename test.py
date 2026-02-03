from extract.data_processor import process_crop_folder, export_to_csv

if __name__ == "__main__":
    df = process_crop_folder("data/crops/test")
    export_to_csv(df, "data/retail_data.csv")
    print(df)
