using Serialization, Printf, Statistics
folder = "temp/bidding/out/every-product-fast"
s = 2
println("share of product-weeks at each tuned WPF11 index (1 = λ 0, 2 = λp 1, ..., 31 = λp 1000, 32 = ∞), then smoothing share index (1 = last week)")
for c in ["coles", "woolworths", "billa", "saveonfoods", "voila", "loblaws", "aeon", "jasons", "parknshop", "watsons", "wellcome", "econsave", "mydin"]
        files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22.jls"), readdir(folder))
        blocks = [deserialize("$folder/$f") for f in files]
        cw = reduce(vcat, [b.choice["WPF11"][:, :, s] for b in blocks]); cs = reduce(vcat, [b.choice["smoothing"][:, :, s] for b in blocks])
        h = [mean(cw .== k) for k in 1:32]
        g = [mean(in(r), cs) for r in (1:1, 2:5, 6:10, 11:15, 16:20, 21:25, 26:30, 31:31)]
        @printf("%-11s WPF 1:%4.2f 2:%4.2f 3-6:%4.2f 7-11:%4.2f 12-16:%4.2f 17-21:%4.2f 22-26:%4.2f 27-31:%4.2f 32:%4.2f | smooth %s\n", c, h[1], h[2], sum(h[3:6]), sum(h[7:11]), sum(h[12:16]), sum(h[17:21]), sum(h[22:26]), sum(h[27:31]), h[32], join([@sprintf("%4.2f", x) for x in g], " "))
end
