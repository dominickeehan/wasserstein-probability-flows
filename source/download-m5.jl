using Downloads

# Downloads the M5 competition files (Walmart unit sales) and unzips the four that
# prepare-m5.jl and prepare-m5-wisconsin.jl read into temp/m5-data/raw. The files are too large to
# track, so they stay under temp. Sources are in data/m5-data-source.md. Run as
# julia source/download-m5.jl.



# Nixtla's copy of the Kaggle files.
url = "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip"
files = ["sales_train_evaluation.csv", "sales_test_evaluation.csv", "calendar.csv", "sell_prices.csv"]

mkpath("temp/m5-data/raw")
Downloads.download(url, "temp/m5-data/m5.zip")
run(`unzip -o -j temp/m5-data/m5.zip $files -d temp/m5-data/raw`)
