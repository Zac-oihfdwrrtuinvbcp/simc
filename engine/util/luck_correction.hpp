// ==========================================================================
// Dedmonwakeen's Raid DPS/TPS Simulator.
// Send questions to natehieter@gmail.com
// ==========================================================================

#pragma once

#include "config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// Luck of one iteration: per kind of random roll, the sum of (outcome - the chance it had), if need be times something known
// before the roll. Whatever the fight does, the true average of every such sum is exactly 0.
struct luck_recorder_t
{
  std::vector<std::string> names;  // only ever grows, so an index stays valid for the whole sim
  std::vector<double> values;

  // A name, or a place in the code (line > 0). Called for every roll of the sim: the last slot of a name is remembered by its address
  void add( const char* name, int line, double luck )
  {
    auto key = reinterpret_cast<std::uintptr_t>( name ) + static_cast<std::uintptr_t>( line ) * 8;
    auto i = static_cast<size_t>( ( static_cast<std::uint64_t>( key ) * 0x9E3779B97F4A7C15ull ) >> ( 64 - CACHE_BITS ) );
    // two rolls that meet at the same entry must not push each other out all the time: the next few are free then
    auto last = i + 7;
    while ( i < last && cache[ i ].name && ( cache[ i ].name != name || cache[ i ].line != line ) )
      i++;
    auto& c = cache[ i ];
    // another name can end up at an address used before, a place in the code can't
    if ( c.name != name || c.line != line || ( line <= 0 && names[ c.slot ] != name ) )
      c = { name, line, find( name, line ) };
    values[ c.slot ] += luck;
  }

  void reset()
  {
    values.assign( values.size(), 0.0 );
  }

private:
  static constexpr int CACHE_BITS = 10;
  struct entry_t
  {
    const char* name = nullptr;
    int line = 0;
    size_t slot = 0;
  };
  std::array<entry_t, ( 1 << CACHE_BITS ) + 7> cache{};

  size_t find( const char* name, int line )
  {
    std::string full( name );
    if ( line > 0 )
      full = full.substr( full.find_last_of( "/\\" ) + 1 ) + ":" + std::to_string( line );

    size_t i = 0;
    while ( i < names.size() && names[ i ] != full )
      i++;
    if ( i == names.size() )
    {
      names.push_back( full );
      values.push_back( 0.0 );
    }
    return i;
  }
};

// Control variates: the part of the metric that follows the luck can be subtracted, as the luck averages 0. Same average, less
// noise.
struct luck_correction_t
{
  struct result_t
  {
    double mean = 0, mean_std_dev = 0, variance_removed = 0;
    std::vector<double> luck_mean, slope;  // per name
  };

  double n = 0;
  std::vector<std::string> names;

  void add( const luck_recorder_t& luck, double metric )
  {
    // same recorder every time: its indices are ours. New ones were 0 in all iterations before
    if ( names.size() < luck.names.size() )
      grow( luck.names.size(), luck.names );

    const size_t size = mean.size();
    n += 1;
    delta.resize( size );
    delta[ 0 ] = metric - mean[ 0 ];
    for ( size_t i = 1; i < size; i++ )
      delta[ i ] = luck.values[ i - 1 ] - mean[ i ];
    for ( size_t i = 0; i < size; i++ )
      for ( size_t j = 0; j <= i; j++ )
        dev[ i * size + j ] += delta[ i ] * delta[ j ] * ( n - 1 ) / n;
    for ( size_t i = 0; i < size; i++ )
      mean[ i ] += delta[ i ] / n;
  }

  // Threads meet the rolls in another order, so by name
  void merge( const luck_correction_t& o )
  {
    if ( o.n == 0 )
      return;

    std::vector<size_t> at( 1, 0 );
    auto all = names;
    for ( const auto& name : o.names )
    {
      size_t i = 0;
      while ( i < all.size() && all[ i ] != name )
        i++;
      if ( i == all.size() )
        all.push_back( name );
      at.push_back( i + 1 );
    }
    grow( all.size(), all );

    const size_t size = mean.size(), o_size = o.mean.size();
    const double total = n + o.n;
    delta.assign( size, 0.0 );
    for ( size_t i = 0; i < o_size; i++ )
      delta[ at[ i ] ] = o.mean[ i ];
    for ( size_t i = 0; i < size; i++ )
      delta[ i ] -= mean[ i ];
    for ( size_t i = 0; i < o_size; i++ )
      for ( size_t j = 0; j <= i; j++ )
        dev[ std::max( at[ i ], at[ j ] ) * size + std::min( at[ i ], at[ j ] ) ] += o.dev[ i * o_size + j ];
    for ( size_t i = 0; i < size; i++ )
      for ( size_t j = 0; j <= i; j++ )
        dev[ i * size + j ] += delta[ i ] * delta[ j ] * n * o.n / total;
    for ( size_t i = 0; i < size; i++ )
      mean[ i ] += delta[ i ] * o.n / total;
    n = total;
  }

  // Least squares of the metric on the luck values, read at luck = 0. Left out: luck that never varies or follows from others
  result_t analyze() const
  {
    result_t r;
    const size_t k = names.size();
    r.luck_mean.assign( mean.empty() ? mean.begin() : mean.begin() + 1, mean.end() );
    r.slope.assign( k, 0.0 );
    if ( mean.empty() )
      return r;
    r.mean = mean[ 0 ];
    if ( n < 2 )
      return r;

    // Cholesky of the luck products, L y = metric products, L z = luck means
    std::vector<double> l( k * k, 0.0 ), y( k, 0.0 ), z( k, 0.0 );
    std::vector<char> used( k, 0 );
    const size_t size = k + 1;
    size_t count = 0;
    for ( size_t c = 0; c < k; c++ )
    {
      const double* row = &dev[ ( c + 1 ) * size ];
      for ( size_t j = 0; j < c; j++ )
      {
        if ( !used[ j ] )
          continue;
        double v = row[ j + 1 ];
        for ( size_t i = 0; i < j; i++ )
          v -= l[ c * k + i ] * l[ j * k + i ];
        l[ c * k + j ] = v / l[ j * k + j ];
      }
      double pivot = row[ c + 1 ];
      for ( size_t i = 0; i < c; i++ )
        pivot -= l[ c * k + i ] * l[ c * k + i ];
      if ( row[ c + 1 ] <= 0 || pivot <= 1e-6 * row[ c + 1 ] )
      {
        for ( size_t i = 0; i < c; i++ )
          l[ c * k + i ] = 0;
        continue;
      }
      used[ c ] = 1;
      count++;
      l[ c * k + c ] = std::sqrt( pivot );
      y[ c ] = row[ 0 ];
      z[ c ] = mean[ c + 1 ];
      for ( size_t i = 0; i < c; i++ )
      {
        y[ c ] -= l[ c * k + i ] * y[ i ];
        z[ c ] -= l[ c * k + i ] * z[ i ];
      }
      y[ c ] /= l[ c * k + c ];
      z[ c ] /= l[ c * k + c ];
    }

    double rest = dev[ 0 ], distance = 0;
    // every kind of roll costs about one iteration to learn: with too few of them the plain mean is as good
    if ( n >= 2.0 * count + 10 )
    {
      for ( size_t c = 0; c < k; c++ )
      {
        r.mean -= y[ c ] * z[ c ];
        rest -= y[ c ] * y[ c ];
        distance += z[ c ] * z[ c ];
      }
      for ( size_t c = k; c-- > 0; )
      {
        if ( !used[ c ] )
          continue;
        double v = y[ c ];
        for ( size_t i = c + 1; i < k; i++ )
          v -= l[ i * k + c ] * r.slope[ i ];
        r.slope[ c ] = v / l[ c * k + c ];
      }
    }
    else
      count = 0;

    const double variance = std::fmax( rest, 0.0 ) / ( n - 1 - count );
    r.mean_std_dev = std::sqrt( variance * ( 1.0 / n + distance ) );
    if ( dev[ 0 ] > 0 )
      r.variance_removed = 1.0 - variance / ( dev[ 0 ] / ( n - 1 ) );
    return r;
  }

private:
  // running means and (lower half) sums of products of deviations. Index 0 is the metric, i + 1 is names[ i ]
  std::vector<double> mean, dev, delta;

  void grow( size_t count, const std::vector<std::string>& all )
  {
    const size_t old = mean.size(), size = count + 1;
    if ( size == old )
      return;
    std::vector<double> d( size * size, 0.0 );
    for ( size_t i = 0; i < old; i++ )
      for ( size_t j = 0; j <= i; j++ )
        d[ i * size + j ] = dev[ i * old + j ];
    dev = std::move( d );
    mean.resize( size, 0.0 );
    names = all;
  }
};
