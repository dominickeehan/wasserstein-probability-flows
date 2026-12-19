using Serialization, Printf, Statistics
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
r = deserialize("temp/bidding/out/woolworths-fine.jls"); nw, ns, n1, n2 = length(r.windows), length(r.shares), length(r.λ1), length(r.λ2)
starts = 2 .+ [0, nw, nw + ns, nw + ns + n1]; sizes = [nw, ns, n1, n2]
for s in 1:3
        A = reduce(hcat, [p[:, s] for p in r.profits])'; b = [x[s] for x in r.clairvoyant]; test = (ceil(Int, 0.5 * r.W) + 2 - r.first_week):length(b); past = [zeros(1, size(A, 2)); cumsum(A, dims = 1)]; base = sum(b[test]) - sum(A[test, 2]); score(v) = 100 * (sum(b[test]) - sum(v)) / base
        println("\ncost ", r.costs[s], ", hindsight best and tuned")
        for (m, name) in enumerate(("window", "smooth", "WPF11", "WPF22"))
                all_g = [1; (starts[m] + 1):(starts[m] + sizes[m]); 2]; h = [score(A[test, k]) for k in all_g]; k = argmin(h)
                tuned(step) = (g = [1; (starts[m] + 1):step:(starts[m] + sizes[m]); 2]; score([A[d, g[last_best(past[d, g])]] for d in test]))
                value = k in (1, length(h)) ? "end" : m == 1 ? string(r.windows[k - 1]) : m == 2 ? @sprintf("%.3f", r.shares[k - 1]) : @sprintf("λ %.2g, λ·median %.2g", (m == 3 ? r.λ1 : r.λ2)[k - 1], (m == 3 ? r.λ1 : r.λ2)[k - 1] * (m == 3 ? r.m1 : r.m2))
                @printf("%-7s hindsight %.1f at %s | tuned on the full list of %d: %.1f, every 4th %.1f, every 12th %.1f\n", name, minimum(h), value, length(all_g), tuned(1), tuned(4), tuned(12))
        end
        for m in (3, 4); l = m == 3 ? r.λ1 .* r.m1 : r.λ2 .* r.m2; println(m == 3 ? "WPF11 " : "WPF22 ", join([@sprintf("%.2g:%.1f", l[k], score(A[test, starts[m] + k])) for k in 1:(m == 3 ? 6 : 4):length(l)], "  ")); end
end
