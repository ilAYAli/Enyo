#pragma once
#include <format>

#include "types.hpp"
#include "board.hpp"
#include "config.hpp"
#include "movelist.hpp"

#include <vector>


namespace syzygy {

extern bool init(const std::string & tb_path);
extern std::string resolve_path(const std::string & tb_path);
extern unsigned largest(); // max piece count of any loaded tablebase, 0 if none

enum Status {
    Error = -1,
    Win,
    Draw,
    Loss,
};

struct RootMove {
    enyo::Move move {};
    Status status {Error};
    int dtz {-1};
};


Status WDL_probe(enyo::Board & board);
std::pair<int, enyo::Move> DTZ_probe(enyo::Board&  board, Status & status, int * dtz = nullptr);
std::vector<RootMove> root_moves(enyo::Board & board, const ::Movelist & root_moves, bool * complete = nullptr);
::Movelist root_WDL_filter(enyo::Board & board, const ::Movelist & root_moves, bool * complete = nullptr);

struct pos {
    uint64_t white {};
    uint64_t black {};
    uint64_t kings {};
    uint64_t queens {};
    uint64_t rooks {};
    uint64_t bishops {};
    uint64_t knights {};
    uint64_t pawns {};
    uint8_t castling {};
    uint8_t rule50 {};
    uint8_t ep {};
    bool turn {};
    uint16_t move {};
};

pos board2pos(enyo::Board & b);

}  // syzygy ns.

template <>
struct std::formatter<syzygy::pos> {
    constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(const syzygy::pos& p, FormatContext& ctx) const {
        return std::format_to(ctx.out(),
            "{{\n"
            "    white:    {:#018x},\n"
            "    black:    {:#018x},\n"
            "    kings:    {:#018x},\n"
            "    queens:   {:#018x},\n"
            "    rooks:    {:#018x},\n"
            "    bishops:  {:#018x},\n"
            "    knights:  {:#018x},\n"
            "    pawns:    {:#018x},\n"
            "    castling: {},\n"
            "    rule50:   {},\n"
            "    ep:       {},\n"
            "    turn:     {},\n"
            "    move:     {}\n"
            "}}",
        p.white,
        p.black,
        p.kings,
        p.queens,
        p.rooks,
        p.bishops,
        p.knights,
        p.pawns,
        p.castling,
        p.rule50,
        p.ep,
        p.turn,
        p.move);
    }
};


#if 0
template <>
struct std::formatter<syzygy::pv_status> {
    constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }

    template <typename FormatContext>
    auto format(const syzygy::pv_status& status, FormatContext& ctx) {
        switch (status) {
            case syzygy::pv_status::PV_OK:
                return std::format_to(ctx.out(), "PV_OK");
            case syzygy::pv_status::PV_FAILED:
                return std::format_to(ctx.out(), "PV_FAILED");
            case syzygy::pv_status::PV_CHECKMATE:
                return std::format_to(ctx.out(), "PV_CHECKMATE");
            case syzygy::pv_status::PV_STALEMATE:
                return std::format_to(ctx.out(), "PV_STALEMATE");
        }
        return std::format_to(ctx.out(), "Unknown");
    }
};
#endif
