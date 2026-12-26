// SPDX-License-Identifier: GPL-3.0-or-later
// UCI protocol loop. The move/square formatting and the WDL model are
// Stockfish's (uci.cpp); the option set is chessil's.
#include "uci.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "misc.h"
#include "movegen.h"
#include "policy.h"
#include "params.h"
#include "position.h"
#include "search.h"
#include "selfplay.h"

namespace Stockfish {

namespace {

int hashMB = 256;  // the Hash option: the engine's tree, or selfplay's game trees

struct WinRateParams {
    double a, b;
};

WinRateParams win_rate_params(const Position& pos) {
    const int material = pos.count<PAWN>() + 3 * pos.count<KNIGHT>() + 3 * pos.count<BISHOP>()
                       + 5 * pos.count<ROOK>() + 9 * pos.count<QUEEN>();

    // The fitted model only uses data for material counts in [17, 78], anchored at 58.
    const double m = std::clamp(material, 17, 78) / 58.0;

    // See github.com/official-stockfish/WDL_model
    constexpr double as[] = {-142.72052667, 372.35176398, -340.71073572, 415.23490212};
    constexpr double bs[] = {5.93832785, 15.61267078, -30.57816876, 69.63866711};

    const double a = ((as[0] * m + as[1]) * m + as[2]) * m + as[3];
    const double b = ((bs[0] * m + bs[1]) * m + bs[2]) * m + bs[3];
    return {a, b};
}

u64 perft(Position& pos, int depth) {
    u64 nodes = 0;
    for (Move m : MoveList<ALL>(pos))
    {
        if (depth <= 1)
        {
            ++nodes;
            continue;
        }
        pos.do_move(m);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    return nodes;
}

class Uci {
   public:
    explicit Uci(char* argv0) :
        directory(CommandLine::get_binary_directory(argv0).string()),
        engine(std::make_unique<Engine>()) {
        networkReady = engine->load_network(directory, evalFile);
        load_book(PolicyBookDefault);
    }

    bool command(const std::string& line);  // false on quit

   private:
    static constexpr const char* PolicyBookDefault = "bt4_it332_policy.bin";
    // A bare file name is looked up next to the binary, like the network.
    void load_book(const std::string& file) {
        engine->wait();
        const std::string path =
          file.empty() || file == "<empty>" ? "" : file.find('/') == std::string::npos ? (std::filesystem::path(directory) / file).string() : file;
        if (load_policy_book(path) && !path.empty())
            sync_cout << "info string loaded policy book " << file << sync_endl;
        else if (!path.empty())
            sync_cout << "info string policy book " << file << " not found; using the selected policy" << sync_endl;
    }
    void options();
    void setoption(std::istringstream& is);
    void position(std::istringstream& is);
    void go(std::istringstream& is);

    std::string             directory;
    std::string             evalFile = EvalFileDefaultName;
    std::unique_ptr<Engine> engine;
    bool                    networkReady = false;
};

void Uci::options() {
    std::cout << "option name Threads type spin default 1 min 1 max 1024\n"
              << "option name Hash type spin default 256 min 16 max 32768\n"
              << "option name EvalFile type string default " << EvalFileDefaultName << "\n"
              << "option name SyzygyPath type string default <empty>\n"
              << "option name SyzygyProbeLimit type spin default 7 min 0 max 7\n"
              << "option name Syzygy50MoveRule type check default true\n"
              << "option name Ponder type check default false\n"
              << "option name PolicyBook type string default " << PolicyBookDefault << "\n"
              << "option name AstraPolicy type string default <embedded>\n"
              << "option name AstraPair type string default <embedded>\n";
    for (const Param& p : params)
        std::cout << "option name " << p.name << " type spin default " << p.value << " min "
                  << p.min << " max " << p.max << "\n";
}

void Uci::setoption(std::istringstream& is) {
    std::string token, name, value;
    is >> token;  // "name"
    while (is >> token && token != "value")
        name += (name.empty() ? "" : " ") + token;
    while (is >> token)
        value += (value.empty() ? "" : " ") + token;

    if (name == "Threads")
        engine->set_threads(std::max(1, std::stoi(value)));
    else if (name == "Hash")
        engine->set_hash(hashMB = std::max(16, std::stoi(value)));
    else if (name == "EvalFile")
    {
        evalFile     = value;
        networkReady = engine->load_network(directory, evalFile);
        sync_cout << "info string " << (networkReady ? "loaded network " : "ERROR: cannot load network ")
                  << evalFile << sync_endl;
    }
    else if (name == "SyzygyPath")
    {
        engine->new_game();
        engine->set_syzygy(value == "<empty>" ? "" : value);
    }
    else if (name == "SyzygyProbeLimit")
    {
        engine->new_game();
        engine->tbOptions.probeLimit = std::stoi(value);
    }
    else if (name == "PolicyBook")
        load_book(value);
    else if (name == "AstraPolicy")
    {
        engine->wait();
        if (!load_astra_policy(value))
            sync_cout << "info string ERROR: cannot load Astra policy " << value << sync_endl;
        else
        {
            engine->new_game();
            if (value == "<none>")
                sync_cout << "info string using policy table" << sync_endl;
            else
                sync_cout << "info string loaded Astra policy " << value << sync_endl;
        }
    }
    else if (name == "AstraPair")  // <embedded>, a pair.bin, or <none> for Stockfish's NNUE
    {
        engine->wait();
        const bool ok = load_astra(value);
        engine->new_game();
        sync_cout << "info string " << (ok ? "leaves valued by the Astra pair " : "ERROR: cannot load Astra pair ")
                  << value << (ok && !astra() ? " (none: NNUE)" : "") << sync_endl;
    }
    else if (name == "Ponder")
        ;  // the GUI decides with go ponder
    else if (name == "Syzygy50MoveRule")
    {
        engine->new_game();
        engine->tbOptions.rule50 = value == "true";
    }
    else
    {
        for (Param& p : params)
            if (name == p.name)
            {
                const int next = std::clamp(std::stoi(value), p.min, p.max);
                if (p.value == next)
                    return;
                engine->wait();
                if (name == "QSearchPlies" || name == "TailWeight" || name == "TailScale")
                    engine->new_game();
                p.value = next;
                return;
            }
        sync_cout << "info string ERROR: no such option: " << name << sync_endl;
    }
}

void Uci::position(std::istringstream& is) {
    std::string token, fen;
    is >> token;
    if (token == "startpos")
    {
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        is >> token;  // "moves"
    }
    else if (token == "fen")
        while (is >> token && token != "moves")
            fen += token + " ";
    else
        return;

    std::vector<std::string> moves;
    while (is >> token)
        moves.push_back(token);
    if (!engine->set_position(fen, moves))
        sync_cout << "info string ERROR: illegal position or move" << sync_endl;
}

void Uci::go(std::istringstream& is) {
    Limits      limits;
    std::string token;
    limits.start = now();
    while (is >> token)
        if (token == "searchmoves")
            while (is >> token)
                limits.searchmoves.push_back(UCIEngine::to_move(engine->position(), token));
        else if (token == "wtime")
            is >> limits.time[WHITE];
        else if (token == "btime")
            is >> limits.time[BLACK];
        else if (token == "winc")
            is >> limits.inc[WHITE];
        else if (token == "binc")
            is >> limits.inc[BLACK];
        else if (token == "movestogo")
            is >> limits.movestogo;
        else if (token == "movetime")
            is >> limits.movetime;
        else if (token == "nodes")
            is >> limits.nodes;
        else if (token == "infinite")
            limits.infinite = true;
        else if (token == "ponder")
            limits.ponder = true;

    if (!networkReady && !astra())  // the pair needs no NNUE
    {
        sync_cout << "info string ERROR: no network loaded" << sync_endl;
        sync_cout << "bestmove 0000" << sync_endl;
        return;
    }
    engine->go(limits);
}

bool Uci::command(const std::string& line) {
    std::istringstream is(line);
    std::string        token;
    is >> std::skipws >> token;

    if (token == "quit")
    {
        engine->stop();
        engine->wait();
        return false;
    }
    if (token == "uci")
    {
        std::cout << "id name chessil\nid author the chessil developers (see AUTHORS)\n";
        options();
        std::cout << "uciok" << std::endl;
    }
    else if (token == "isready")
        sync_cout << "readyok" << sync_endl;
    else if (token == "ucinewgame")
        engine->new_game();
    else if (token == "setoption")
        setoption(is);
    else if (token == "position")
        position(is);
    else if (token == "go")
        go(is);
    else if (token == "stop")
        engine->stop();
    else if (token == "ponderhit")
        engine->ponderhit();
    else if (token == "eval")
        sync_cout << engine->trace_eval() << sync_endl;
    else if (token == "bench")
    {
        int nodes = 2000;
        is >> nodes;
        engine->bench(nodes);
    }
    else if (token == "selfplay")  // training mode: selfplay [sims N] [frc PCT]
    {                              //   [threads N] [policy FILE | astrapolicy FILE] [net FILE] [games N] [seed N] [men N] [stop N] [finish FD] [noise PCT] [alpha X100]
        SelfPlayConfig config;
        for (std::string key; is >> key;)
        {
            if (key == "sims") is >> config.sims;
            else if (key == "net") is >> config.netFile;
            else if (key == "frc") is >> config.frcPct;
            else if (key == "threads") is >> config.threads;
            else if (key == "policy") is >> config.policyFile;
            else if (key == "astrapolicy") is >> config.astraPolicyFile;
            else if (key == "games") is >> config.games;
            else if (key == "seed") is >> config.seed;
            else if (key == "men") is >> config.men;
            else if (key == "sample") is >> config.sample;
            else if (key == "stop") is >> config.stop;
            else if (key == "finish") is >> config.finish;
            else if (key == "noise") is >> config.noise;
            else if (key == "alpha") is >> config.alpha;
            else
            {
                sync_cout << "info string ERROR: selfplay has no " << key << sync_endl;
                return true;
            }
        }
        if (!config.astraPolicyFile.empty() && !config.policyFile.empty())
        {
            sync_cout << "info string ERROR: specify one selfplay policy" << sync_endl;
            return true;
        }
        // A missing model must not silently produce a training stream from another prior.
        if (!config.astraPolicyFile.empty() && !load_astra_policy(config.astraPolicyFile))
        {
            sync_cout << "info string ERROR: cannot load Astra policy " << config.astraPolicyFile << sync_endl;
            return true;
        }
        if (!config.policyFile.empty())
            load_astra_policy("<none>");
        config.hashMB    = hashMB;  // the games' engines share the Hash
        config.tbOptions = engine->tbOptions;
        engine->set_hash(16);
        selfplay(config);
    }
    else if (token == "perft")
    {
        int depth = 1;
        is >> depth;
        engine->wait();
        sync_cout << "Nodes searched: " << perft(engine->position(), depth) << sync_endl;
    }
    else if (token == "d")
        sync_cout << engine->position() << sync_endl;
    else if (!token.empty())
        sync_cout << "info string Unknown command: " << line << sync_endl;
    return true;
}

}  // namespace

double UCIEngine::win_rate_model(Value v, const Position& pos) {
    const auto [a, b] = win_rate_params(pos);
    return 1 / (1 + std::exp((a - double(v)) / b));
}

int UCIEngine::to_cp(Value v, const Position& pos) {
    return int(std::round(100 * int(v) / win_rate_params(pos).a));
}

std::string UCIEngine::square(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

std::string UCIEngine::move(Move m, bool chess960) {
    if (m == Move::none())
        return "(none)";
    if (m == Move::null())
        return "0000";

    const Square from = m.from_sq();
    Square       to   = m.to_sq();
    if (m.type_of() == CASTLING && !chess960)
        to = make_square(to > from ? FILE_G : FILE_C, rank_of(from));

    std::string s = square(from) + square(to);
    if (m.type_of() == PROMOTION)
        s += " pnbrqk"[m.promotion_type()];
    return s;
}

Move UCIEngine::to_move(const Position& pos, std::string str) {
    std::transform(str.begin(), str.end(), str.begin(), [](unsigned char c) { return std::tolower(c); });
    for (Move m : MoveList<ALL>(pos))
        if (str == move(m, pos.is_chess960()))
            return m;
    return Move::none();
}

void uci_loop(int argc, char* argv[]) {
    Uci         uci(argv[0]);
    std::string line;

    if (argc > 1)  // run the command line, e.g. "chessil bench 5000"
    {
        for (int i = 1; i < argc; ++i)
            line += std::string(i > 1 ? " " : "") + argv[i];
        uci.command(line);
        uci.command("quit");
        return;
    }
    while (std::getline(std::cin, line) && uci.command(line))
    {}
    uci.command("quit");
}

}  // namespace Stockfish
