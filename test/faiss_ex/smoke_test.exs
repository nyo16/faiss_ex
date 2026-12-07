defmodule FaissEx.SmokeTest do
  # One end-to-end pass over the binding on every device this build
  # supports: the host everywhere, plus {:cuda, 0} on a CUDA build
  # (USE_CUDA=true, the switch test_helper.exs uses). Results are checked
  # against a brute-force search written in Elixir, so a FAISS bump or a GPU
  # build that returns wrong neighbours fails here even when CPU and GPU
  # agree with each other.
  use ExUnit.Case, async: true

  alias FaissEx.Index

  @dim 16
  @n 500
  @k 5

  @tag :tmp_dir
  test "exact search matches brute force on every device, before and after a file round trip",
       %{tmp_dir: tmp_dir} do
    vectors = vectors(@n, {1, 2, 3})
    queries = [hd(vectors) | vectors(7, {4, 5, 6})]
    path = Path.join(tmp_dir, "smoke.index")

    for device <- devices() do
      {:ok, index} = Index.new(@dim, "Flat", device: device)
      assert index.device == device
      :ok = Index.add(index, vectors)
      assert {:ok, @n} = Index.ntotal(index)
      assert_exact_neighbours(index, vectors, queries)

      {:ok, host} = to_host(index)
      :ok = Index.to_file(host, path)
      {:ok, loaded} = Index.from_file(path)
      {:ok, loaded} = to_device(loaded, device)

      assert loaded.device == device
      assert {:ok, @n} = Index.ntotal(loaded)
      assert_exact_neighbours(loaded, vectors, queries)
    end
  end

  defp devices do
    if System.get_env("USE_CUDA") == "true", do: [:host, {:cuda, 0}], else: [:host]
  end

  defp to_host(%Index{device: :host} = index), do: {:ok, index}
  defp to_host(index), do: Index.gpu_to_cpu(index)

  defp to_device(index, :host), do: {:ok, index}
  defp to_device(index, {:cuda, id}), do: Index.cpu_to_gpu(index, id)

  # Coordinates are multiples of 1/64 in (0, 4]: exact in f32, and so are
  # their squared distances, so the f64 brute force below and FAISS's f32
  # arithmetic agree to the last bit.
  defp vectors(count, seed) do
    {rows, _state} =
      Enum.map_reduce(1..count, :rand.seed_s(:exsss, seed), fn _, state ->
        Enum.map_reduce(1..@dim, state, fn _, state ->
          {int, state} = :rand.uniform_s(256, state)
          {int / 64, state}
        end)
      end)

    rows
  end

  defp assert_exact_neighbours(%Index{device: device} = index, vectors, queries) do
    {:ok, %{labels: labels, distances: distances}} = Index.search(index, queries, @k)
    assert length(labels) == length(queries)

    for {query, row_labels, row_distances} <- Enum.zip([queries, labels, distances]) do
      all = vectors |> Enum.map(&l2_squared(query, &1)) |> List.to_tuple()
      expected = all |> Tuple.to_list() |> Enum.sort() |> Enum.take(@k)

      assert length(Enum.uniq(row_labels)) == @k
      assert Enum.all?(row_labels, &(&1 in 0..(@n - 1)))

      # The k smallest distances, in order...
      assert_close(row_distances, expected, device)
      # ...and each label is a vector at that distance (holds under ties).
      assert_close(Enum.map(row_labels, &elem(all, &1)), row_distances, device)
    end
  end

  defp assert_close(actual, expected, device) do
    assert length(actual) == length(expected)

    for {a, e} <- Enum.zip(actual, expected) do
      assert_in_delta a,
                      e,
                      1.0e-3,
                      "on #{inspect(device)}: #{inspect(actual)} vs #{inspect(expected)}"
    end
  end

  defp l2_squared(a, b) do
    a |> Enum.zip(b) |> Enum.reduce(0.0, fn {x, y}, acc -> acc + (x - y) * (x - y) end)
  end
end
