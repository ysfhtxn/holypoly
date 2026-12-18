#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Count = std::uint64_t;
using Histogram = std::vector<Count>;

struct CandidateRules {
    Count max_interruption_nt;
    Count min_target_nt;
    double min_target_fraction;
};

// Histograms are indexed by length in nt. Positions increase across FASTA lines.
class Runs {
public:
    explicit Runs(const CandidateRules& rules) : rules_(rules) {}

    void add_target(Count position) {
        if (position - last_target_ > 1) {
            close_exact();
        }
        if (position - last_target_ - 1 > rules_.max_interruption_nt) {
            close_candidate();
        }
        if (candidate_targets_ == 0) {
            candidate_start_ = position;
        }
        ++exact_length_;
        ++candidate_targets_;
        last_target_ = position;
    }

    // Contig boundaries and ambiguous bases terminate both kinds of run.
    void close() {
        close_exact();
        close_candidate();
    }

    Histogram exact{0};
    Histogram candidate{0};

private:
    static void increment(Histogram& histogram, Count length) {
        if (length >= histogram.size()) {
            histogram.resize(length + 1);
        }
        ++histogram[length];
    }

    void close_exact() {
        if (exact_length_ > 0) {
            increment(exact, exact_length_);
            exact_length_ = 0;
        }
    }

    void close_candidate() {
        if (candidate_targets_ >= rules_.min_target_nt) {
            const Count span = last_target_ - candidate_start_ + 1;
            if (static_cast<double>(candidate_targets_) / span >=
                rules_.min_target_fraction) {
                increment(candidate, span);
            }
        }
        candidate_targets_ = 0;
    }

    const CandidateRules& rules_;
    Count last_target_ = 0;
    Count exact_length_ = 0;
    Count candidate_start_ = 0;
    Count candidate_targets_ = 0;
};

static Count at_length(const Histogram& histogram, Count length) {
    return length < histogram.size() ? histogram[length] : 0;
}

static void scan(const char* fasta_path, const CandidateRules& rules) {
    std::vector<char> buffer(1 << 20);
    std::ifstream fasta;
    fasta.rdbuf()->pubsetbuf(buffer.data(), buffer.size());
    fasta.open(fasta_path, std::ios::binary);
    if (!fasta) {
        throw std::runtime_error("could not open the FASTA");
    }

    Runs a(rules);
    Runs t(rules);
    Count records = 0, bases = 0, a_bases = 0, t_bases = 0, ambiguous_bases = 0;
    std::string line;
    while (std::getline(fasta, line)) {
        if (line.empty()) {
            continue;
        }
        if (line.front() == '>') {
            a.close();
            t.close();
            ++records;
            continue;
        }
        for (char base : line) {
            if (base == '\r' || base == ' ' || base == '\t') {
                continue;
            }
            if (records == 0) {
                throw std::runtime_error("sequence data precede the first FASTA header");
            }
            ++bases;
            switch (base) {
            case 'A': case 'a':
                a.add_target(bases);
                ++a_bases;
                break;
            case 'T': case 't':
                t.add_target(bases);
                ++t_bases;
                break;
            case 'C': case 'c': case 'G': case 'g':
                break;
            case 'N': case 'n': case 'R': case 'r': case 'Y': case 'y':
            case 'S': case 's': case 'W': case 'w': case 'K': case 'k':
            case 'M': case 'm': case 'B': case 'b': case 'D': case 'd':
            case 'H': case 'h': case 'V': case 'v':
                a.close();
                t.close();
                ++ambiguous_bases;
                break;
            default:
                throw std::runtime_error("invalid FASTA base at offset " +
                                         std::to_string(bases));
            }
        }
    }
    if (fasta.bad() || !fasta.eof()) {
        throw std::runtime_error("could not finish reading the FASTA");
    }
    if (bases == 0) {
        throw std::runtime_error("the FASTA has no sequence bases");
    }
    a.close();
    t.close();

    const auto row_count = std::max({a.exact.size(), t.exact.size(),
                                     a.candidate.size(), t.candidate.size()});
    std::cout << "length_nt\texact_polyA_count\texact_polyT_count"
                 "\tcandidate_polyA_count\tcandidate_polyT_count\n";
    for (Count length = 1; length < row_count; ++length) {
        std::cout << length << '\t' << at_length(a.exact, length) << '\t'
                  << at_length(t.exact, length) << '\t'
                  << at_length(a.candidate, length) << '\t'
                  << at_length(t.candidate, length) << '\n';
    }
    std::cerr << "record_count\t" << records << "\nsequence_bases\t" << bases
              << "\nA_bases\t" << a_bases << "\nT_bases\t" << t_bases
              << "\nambiguous_bases\t" << ambiguous_bases << '\n';
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) {
            throw std::runtime_error("usage: scan FASTA MAX_GAP MIN_TARGET MIN_FRACTION");
        }
        const CandidateRules rules{std::stoull(argv[2]), std::stoull(argv[3]),
                                   std::stod(argv[4])};
        if (rules.min_target_nt == 0 || !(rules.min_target_fraction > 0.0 &&
                                           rules.min_target_fraction <= 1.0)) {
            throw std::runtime_error("invalid candidate thresholds");
        }
        scan(argv[1], rules);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
