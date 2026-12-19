U="https%3A%2F%2Fonline-price-watch.consumer.org.hk%2Fopw%2Fopendata%2Fpricewatch_en.csv"
[ -s "temp/hong-kong-prices/download/$1.csv" ] || curl -sfL -m 90 --retry 2 "https://api.data.gov.hk/v1/historical-archive/get-file?url=$U&time=$2" -o "temp/hong-kong-prices/download/$1.csv" || echo "failed $1"
