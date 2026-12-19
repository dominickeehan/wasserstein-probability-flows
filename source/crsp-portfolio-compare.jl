using Serialization, Printf, Dates, Statistics

# Compares the results files of crsp-portfolio-sweep.jl in two folders, such as the same job run on
# this computer and on the HPC. For each file in both, it gives the largest difference in losses of
# each setting and method with the share of losses that differ by more than 1e-4, and the largest
# difference in effective sample sizes of each method. Run it from the repository root with
#       julia source/crsp-portfolio-compare.jl folder folder



first_folder, second_folder = ARGS
for file in sort(intersect(readdir(first_folder), readdir(second_folder)))

        endswith(file, ".jls") || continue
        a, b = deserialize(joinpath(first_folder, file)), deserialize(joinpath(second_folder, file))
        println(file)
        for setting in sort(collect(keys(a.L))), method in sort(collect(keys(a.L[setting])))
                held = .!isnan.(a.L[setting][method])
                difference = abs.(a.L[setting][method][held] .- b.L[setting][method][held])
                @printf("        ρ %.1f α %.2f %-9s largest loss difference %.1e, share above 1e-4 %.4f\n", setting..., method, maximum(difference), mean(difference .> 1e-4))
        end
        for method in sort(collect(keys(a.ess))); @printf("        %-9s largest effective sample size difference %.1e\n", method, maximum(abs.(a.ess[method] .- b.ess[method]))); end

end
